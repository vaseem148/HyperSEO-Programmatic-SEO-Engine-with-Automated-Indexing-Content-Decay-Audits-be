"""Test fixtures.

Each test session gets a *fresh* database: a throwaway embedded PostgreSQL (pgserver) in a temp
directory locally, or TEST_DATABASE_URL in CI (a postgres:16 service container).
Migrations run once; every database test starts from empty tables.
"""

import os
import tempfile
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text

from app.core.config import Settings
from app.core.db import Database
from app.core.jobs import JobRunner
from app.main import create_app
from app.models import Base
from app.tasks import register_tasks

WEB_ORIGIN = "http://localhost:3006"


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    # Not DATABASE_URL: the tests empty every table, so a real database must not be picked up.
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        yield url
        return
    import pgserver

    data_dir = Path(tempfile.mkdtemp(prefix="hyperseo-test-pg-"))
    server = pgserver.get_server(data_dir, cleanup_mode="delete")  # type: ignore[attr-defined]
    yield str(server.get_uri())
    server.cleanup()


def make_settings(database_url: str, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "env": "test",
        "database_url": database_url,
        "run_jobs": False,
        "seed_on_empty": False,
        "rate_limit_enabled": False,
        "ai_enabled": False,
        "argon2_memory_kib": 8192,
        "argon2_time_cost": 1,
        "log_level": "WARNING",
        "web_origin": WEB_ORIGIN,
        "web_revalidate_url": None,
        "db_pool_size": 25,
        "db_max_overflow": 30,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture(scope="session")
def settings(database_url: str) -> Settings:
    return make_settings(database_url)


@pytest.fixture(scope="session")
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        yield application


async def truncate(database: Database) -> None:
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    async with database.engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))


@pytest.fixture
async def db(app: FastAPI) -> Database:
    database: Database = app.state.db
    await truncate(database)
    return database


@pytest.fixture
async def client(app: FastAPI, db: Database) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.fixture
def runner(app: FastAPI, db: Database, settings: Settings) -> JobRunner:
    """The real job handlers, run on demand with `await runner.drain()`."""
    job_runner = JobRunner(db)
    register_tasks(job_runner, db, settings, app.state.box, app.state.http)
    return job_runner
