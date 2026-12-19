"""The per-project simulation clock: "Advance 7 / 30 days" runs drip waves, index timelines,
search metrics, URL inspections, refresh-task evaluation and a decay audit, day by day."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from typing import Any

import httpx
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.crypto import SecretBox
from app.core.db import Database
from app.core.errors import AppError, NotFound
from app.core.jobs import enqueue
from app.modules.audits.service import advance_tasks, run_audit
from app.modules.indexing.service import run_inspection_scheduler, submit_indexnow
from app.modules.indexing.states import ensure_discovered
from app.modules.pages.models import Page
from app.modules.projects.access import require_project
from app.modules.projects.models import Project, Role
from app.modules.projects.service import settings_of
from app.modules.publishing.service import drip_due
from app.sim.service import DATA_DELAY_DAYS, apply_sim_index, generate_metrics

JOB_KIND = "sim_advance"
Progress = Callable[[int, str], Awaitable[None]]


async def enqueue_advance(
    db: Database, project_id: uuid.UUID, days: int, user_id: uuid.UUID
) -> tuple[int, bool]:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        if not project.simulated:
            raise AppError("NOT_SIMULATED", "Only simulated projects have a simulation clock", 409)
        queued = await enqueue(
            session,
            JOB_KIND,
            {"projectId": str(project_id), "days": days},
            project_id=project_id,
            dedupe_key=f"sim:{project_id}",
            max_attempts=1,
        )
    return queued.id, queued.joined


async def sync_metrics(db: Database, project_id: uuid.UUID) -> int:
    """Index timelines up to today, then metrics up to today-2 (Search Console delay)."""
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id, with_for_update=True)
        if project is None:
            raise NotFound("Project")
        await apply_sim_index(session, project, project.today())
        await session.flush()
        end = project.today() - timedelta(days=DATA_DELAY_DAYS)
        through_raw = (project.sim or {}).get("metricsThrough")
        if through_raw:
            start = date.fromisoformat(through_raw) + timedelta(days=1)
        else:
            first = await session.scalar(
                select(func.min(Page.first_published_at)).where(Page.project_id == project.id)
            )
            if first is None:
                return 0
            start = first.date()
        rows = await generate_metrics(session, project, start, end)
        if end >= start:
            project.sim = {**(project.sim or {}), "metricsThrough": end.isoformat()}
        return rows


async def advance(
    db: Database,
    settings: Settings,
    box: SecretBox,
    http: httpx.AsyncClient,
    project_id: uuid.UUID,
    days: int,
    progress: Progress | None = None,
) -> dict[str, Any]:
    async def report(pct: int, message: str) -> None:
        if progress is not None:
            await progress(pct, message)

    published = held = 0
    for step in range(days):
        async with db.session() as session, session.begin():
            project = await session.get(Project, project_id, with_for_update=True)
            if project is None:
                raise NotFound("Project")
            if not project.simulated:
                raise AppError("NOT_SIMULATED", "Not a simulated project", 409)
            project.clock_offset_days += 1
            wave = await drip_due(session, project, project.today())
            await ensure_discovered(session, project.id, project.now())
            auto = settings_of(project).indexnow_auto
        published += wave.published
        held += wave.held
        if wave.published and auto:
            await submit_indexnow(db, settings, http, project_id)
        if step % 5 == 4:
            await report(5 + int(40 * (step + 1) / days), f"Day {step + 1} of {days}")
    await report(50, "Crawling, indexing and search traffic")
    rows = await sync_metrics(db, project_id)
    await report(70, "URL inspections")
    inspections = await run_inspection_scheduler(
        db, settings, box, http, project_id, max_per_run=150
    )
    await report(80, "Refresh tasks")
    tasks = await advance_tasks(db, project_id)
    await report(90, "Decay audit")
    audit = await run_audit(db, project_id)
    async with db.session() as session:
        project = await session.get(Project, project_id)
        assert project is not None
        today = project.today().isoformat()
    return {
        "days": days,
        "today": today,
        "published": published,
        "held": held,
        "metricRows": rows,
        "inspections": inspections,
        "tasks": tasks,
        "audit": {k: audit[k] for k in ("auditId", "asOf", "flagged")},
    }
