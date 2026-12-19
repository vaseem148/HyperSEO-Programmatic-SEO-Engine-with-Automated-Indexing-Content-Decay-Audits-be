"""FastAPI application factory and lifespan.

Startup order: resolve the database (embedded Postgres in dev when DATABASE_URL is unset) ->
run migrations (advisory-locked) -> start the realtime listener -> seed demo data if the database
is empty -> start the job runner. Shutdown reverses it.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from app.ai.claude import ClientFactory
from app.ai.features import AiServices
from app.ai.router import router as ai_router
from app.core.config import Settings, get_settings
from app.core.crypto import SecretBox
from app.core.db import Database, resolve_database_url
from app.core.errors import install_error_handlers
from app.core.jobs import JobRunner
from app.core.logging import RequestContextMiddleware, configure_logging
from app.core.migrate import upgrade_to_head
from app.core.ratelimit import RateLimiter
from app.core.realtime import RealtimeHub
from app.modules.audits.router import router as audits_router
from app.modules.auth.router import router as auth_router
from app.modules.datasets.router import router as datasets_router
from app.modules.indexing.router import router as indexing_router
from app.modules.pages.router import router as pages_router
from app.modules.projects.router import router as projects_router
from app.modules.publishing.router import public as public_router
from app.modules.publishing.router import router as publishing_router
from app.modules.realtime.router import router as realtime_router
from app.modules.templates.router import router as templates_router
from app.seed.runner import seed_if_empty
from app.tasks import register_tasks

log = structlog.get_logger("app")

DESCRIPTION = """
Programmatic SEO engine for bilingual (English / Arabic) Dubai landing pages.

* **Datasets + templates -> pages.** Generation is a background job (`POST
  /api/templates/{id}/generate` returns 202 + job id; progress over the WebSocket). It is
  idempotent: pages are keyed by (project, locale, path) and only changed content gets a new
  revision and `lastmod`.
* **Quality gates** hold thin, duplicate or broken pages: held pages are served `noindex` and left
  out of sitemaps.
* **Indexing**: IndexNow (deduped by content hash), Search Console sitemap submission and URL
  Inspection with an atomic quota ledger. Demo projects use a clearly labelled simulator.
* **Decay audits** detect, diagnose and prioritise traffic loss; refresh tasks measure impact with
  difference-in-differences.
* Public endpoints (`/api/public/...`) feed the published site, sitemaps and robots.txt.
* Errors look like `{"error": {"code", "message", "details"}}`.
"""


def create_app(
    settings: Settings | None = None, *, ai_client_factory: ClientFactory | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json=settings.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        urls = await asyncio.to_thread(resolve_database_url, settings)
        await asyncio.to_thread(upgrade_to_head, urls.sqlalchemy)
        db = Database(urls, pool_size=settings.db_pool_size, max_overflow=settings.db_max_overflow)
        hub = RealtimeHub(urls.asyncpg)
        http = httpx.AsyncClient(timeout=30, headers={"User-Agent": "HyperSEO/1.0"})
        app.state.db = db
        app.state.hub = hub
        app.state.http = http
        await hub.start()
        if settings.seed_on_empty:
            await seed_if_empty(db, settings)
        runner: JobRunner | None = None
        if settings.run_jobs:
            runner = JobRunner(
                db,
                workers=settings.job_workers,
                poll_seconds=settings.worker_poll_seconds,
                tick_seconds=settings.scheduler_interval_seconds,
            )
            register_tasks(runner, db, settings, app.state.box, http)
            await runner.start()
        app.state.runner = runner
        log.info(
            "startup_complete",
            env=settings.env,
            jobs=runner is not None,
            realtime=hub.listening,
            ai=app.state.ai.claude.enabled,
        )
        try:
            yield
        finally:
            if runner is not None:
                await runner.stop()
            await hub.stop()
            await http.aclose()
            await db.dispose()

    app = FastAPI(
        title="HyperSEO API",
        version=settings.app_version,
        description=DESCRIPTION,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.limiter = RateLimiter(enabled=settings.rate_limit_enabled)
    app.state.box = SecretBox(settings.secrets_key)
    app.state.ai = AiServices.create(settings, ai_client_factory)
    app.state.runner = None
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )
    # Added last = outermost: every response (CORS preflights and errors too) gets a request ID.
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)

    for router in (
        auth_router,
        projects_router,
        datasets_router,
        templates_router,
        pages_router,
        publishing_router,
        indexing_router,
        audits_router,
        ai_router,
        public_router,
        realtime_router,
    ):
        app.include_router(router, prefix="/api")

    @app.get("/api/health", tags=["ops"])
    async def health(request: Request) -> JSONResponse:
        """Liveness + readiness: database reachable, migration revision, realtime listener."""
        body: dict[str, Any] = {
            "status": "ok",
            "version": settings.app_version,
            "env": settings.env,
            "serverTime": datetime.now(UTC).isoformat(),
        }
        try:
            db: Database = request.app.state.db
            async with db.session() as session:
                body["migration"] = await session.scalar(
                    text("SELECT version_num FROM alembic_version")
                )
            body["database"] = "ok"
        except Exception as exc:
            body.update(status="degraded", database="unavailable", error=type(exc).__name__)
            return JSONResponse(body, status_code=503)
        hub: RealtimeHub = request.app.state.hub
        body["realtime"] = "listening" if hub.listening else "reconnecting"
        body["jobs"] = request.app.state.runner is not None
        body["ai"] = request.app.state.ai.claude.status
        return JSONResponse(body)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {"name": "HyperSEO API", "docs": "/api/docs", "health": "/api/health"}

    return app


app = create_app()
