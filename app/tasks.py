"""Background job handlers and periodic tasks (run by the in-process, Postgres-backed JobRunner)."""

import uuid
from datetime import date, timedelta
from typing import Any

import httpx
import structlog
from sqlalchemy import delete, func, select

from app.core.config import Settings
from app.core.crypto import SecretBox
from app.core.db import Database
from app.core.jobs import (
    ClaimedJob,
    JobRunner,
    enqueue,
    purge_finished,
    report_progress,
    requeue_expired_leases,
)
from app.modules.audits.service import (
    AUDIT_JOB,
    advance_tasks,
    queue_weekly_audits,
    run_audit,
)
from app.modules.auth.models import WsTicket
from app.modules.indexing.service import run_inspection_scheduler, submit_indexnow
from app.modules.pages import generation
from app.modules.projects.models import Project, ProjectSecret
from app.modules.projects.service import GSC_SECRET
from app.modules.publishing.service import drip_due, revalidate
from app.modules.search import ingest
from app.sim import clock
from app.sim.service import DATA_DELAY_DAYS

log = structlog.get_logger("tasks")


def register_tasks(
    runner: JobRunner,
    db: Database,
    settings: Settings,
    box: SecretBox,
    http: httpx.AsyncClient,
) -> None:
    def progress_for(job: ClaimedJob) -> Any:
        async def progress(pct: int, message: str) -> None:
            await report_progress(db, job, pct, message)

        return progress

    @runner.handler(generation.JOB_KIND)
    async def generate(job: ClaimedJob) -> dict[str, Any]:
        user = job.payload.get("userId")
        return await generation.run_generation(
            db,
            settings,
            uuid.UUID(job.payload["templateId"]),
            job_id=job.id,
            user_id=uuid.UUID(user) if user else None,
            progress=progress_for(job),
        )

    @runner.handler("revalidate")
    async def revalidate_site(job: ClaimedJob) -> dict[str, Any]:
        async with db.session() as session:
            project = await session.get(Project, uuid.UUID(job.payload["projectId"]))
        if project is None:
            return {"skipped": True}
        ok = await revalidate(settings, project.slug, http)
        return {"revalidated": ok}

    @runner.handler("indexnow_sync")
    async def indexnow_sync(job: ClaimedJob) -> dict[str, Any]:
        out = await submit_indexnow(db, settings, http, uuid.UUID(job.payload["projectId"]))
        return out.model_dump(by_alias=True)

    @runner.handler(clock.JOB_KIND)
    async def sim_advance(job: ClaimedJob) -> dict[str, Any]:
        return await clock.advance(
            db,
            settings,
            box,
            http,
            uuid.UUID(job.payload["projectId"]),
            int(job.payload["days"]),
            progress_for(job),
        )

    @runner.handler(ingest.JOB_KIND)
    async def gsc_ingest(job: ClaimedJob) -> dict[str, Any]:
        return await ingest.ingest_project(
            db, settings, box, http, uuid.UUID(job.payload["projectId"])
        )

    @runner.handler(AUDIT_JOB)
    async def decay_audit(job: ClaimedJob) -> dict[str, Any]:
        project_id = uuid.UUID(job.payload["projectId"])
        await advance_tasks(db, project_id)
        return await run_audit(db, project_id)

    async def requeue() -> None:
        await requeue_expired_leases(db)

    async def purge_jobs() -> None:
        await purge_finished(db, older_than=timedelta(days=2))

    async def purge_tickets() -> None:
        async with db.session() as session, session.begin():
            await session.execute(
                delete(WsTicket).where(WsTicket.expires_at < func.now() - timedelta(hours=1))
            )

    async def drip_tick() -> None:
        """Real (non-simulated) projects in drip mode publish one wave per day."""
        async with db.session() as session:
            ids = list(
                (
                    await session.scalars(
                        select(Project.id).where(
                            Project.simulated.is_(False),
                            Project.settings["publish_mode"].astext == "drip",
                        )
                    )
                ).all()
            )
        for project_id in ids:
            async with db.session() as session, session.begin():
                project = await session.get(Project, project_id, with_for_update=True)
                if project is not None:
                    await drip_due(session, project, project.today())

    async def sim_catch_up() -> None:
        """Simulated projects live on the real calendar: extend their data as days pass."""
        async with db.session() as session:
            projects = list(
                (await session.scalars(select(Project).where(Project.simulated.is_(True)))).all()
            )
            due = [
                p.id
                for p in projects
                if (p.sim or {}).get("metricsThrough")
                and date.fromisoformat(p.sim["metricsThrough"])
                < p.today() - timedelta(days=DATA_DELAY_DAYS)
            ]
        for project_id in due:
            try:
                await clock.sync_metrics(db, project_id)
                await advance_tasks(db, project_id)
            except Exception:
                log.exception("sim_catch_up_failed", project_id=str(project_id))

    async def weekly_audit() -> None:
        if await queue_weekly_audits(db):
            runner.wake()

    async def inspections() -> None:
        """Daily URL Inspection run for real projects with Search Console connected."""
        async with db.session() as session:
            ids = list(
                (
                    await session.scalars(select(Project.id).where(Project.simulated.is_(False)))
                ).all()
            )
        for project_id in ids:
            try:
                await run_inspection_scheduler(db, settings, box, http, project_id)
            except Exception:
                log.exception("inspection_run_failed", project_id=str(project_id))

    async def search_data() -> None:
        """Queue Search Console ingestion for every real project with credentials."""
        async with db.session() as session, session.begin():
            ids = await session.scalars(
                select(Project.id)
                .join(ProjectSecret, ProjectSecret.project_id == Project.id)
                .where(Project.simulated.is_(False), ProjectSecret.kind == GSC_SECRET)
            )
            for project_id in ids.all():
                await enqueue(
                    session,
                    ingest.JOB_KIND,
                    {"projectId": str(project_id)},
                    project_id=project_id,
                    dedupe_key=f"gsc:{project_id}",
                )

    runner.every("requeue-expired-leases", 60, requeue)
    runner.every("purge-finished-jobs", 3600, purge_jobs)
    runner.every("purge-ws-tickets", 900, purge_tickets)
    runner.every("drip-publishing", 900, drip_tick)
    runner.every("sim-catch-up", 3600, sim_catch_up)
    runner.every("weekly-decay-audit", 6 * 3600, weekly_audit)
    runner.every("url-inspections", 6 * 3600, inspections)
    runner.every("search-console-data", 6 * 3600, search_data)
