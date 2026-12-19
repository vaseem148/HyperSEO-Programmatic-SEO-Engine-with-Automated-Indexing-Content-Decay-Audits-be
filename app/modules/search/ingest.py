"""Real Search Console ingestion (projects with a connected service account).

* Daily page metrics: one `searchAnalytics.query` per day with dimensions [page]. Asking for one
  day at a time keeps each request under the API's row limits; results over 25,000 rows are
  paginated with `startRow`.
* Weekly page x query metrics: dimensions [page, query] over each complete Monday-Sunday week.
* Only final data: Search Console reports with a 2-3 day delay, so ingestion stops at today-3 and
  asks for `dataState: final`.
* First run: backfills about 16 months (what Search Console keeps), a bounded number of days per
  run. Each day commits together with the cursor (`gsc_ingest_state.last_day`), so a crash or a
  quota error resumes where it stopped, and re-reading a day is an upsert, not a double count.

Position is stored impression-weighted (`position * impressions`) like the simulator does.
"""

import uuid
from datetime import date, timedelta
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx
import structlog
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.crypto import SecretBox
from app.core.db import Database
from app.core.errors import AppError
from app.core.jobs import enqueue
from app.modules.indexing.clients import GscClient
from app.modules.indexing.providers import gsc_client
from app.modules.pages.models import Page
from app.modules.projects.access import require_project
from app.modules.projects.models import Project, ProjectSecret, Role
from app.modules.projects.service import GSC_SECRET, data_as_of, load_gsc_credentials
from app.modules.publishing.service import public_url
from app.modules.search.models import IngestState, PageDaily, PageQueryWeekly

log = structlog.get_logger("gsc")

JOB_KIND = "gsc_ingest"
RETENTION_DAYS = 480  # about 16 months
MAX_DAYS_PER_RUN = 60
UPSERT_CHUNK = 1_000


def normalize_url(url: str) -> str:
    """Search Console reports percent-encoded URLs; our Arabic paths are stored decoded."""
    parts = urlsplit(url)
    path = unquote(parts.path).rstrip("/") or "/"
    return f"{(parts.hostname or '').lower()}{path}"


async def enqueue_ingest(
    db: Database, project_id: uuid.UUID, user_id: uuid.UUID
) -> tuple[int, bool]:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        if project.simulated:
            raise AppError("SIMULATED", "Simulated projects generate their own search data", 409)
        if await session.get(ProjectSecret, (project_id, GSC_SECRET)) is None:
            raise AppError("GSC_NOT_CONNECTED", "Connect Search Console in Settings first", 409)
        queued = await enqueue(
            session,
            JOB_KIND,
            {"projectId": str(project_id)},
            project_id=project_id,
            dedupe_key=f"gsc:{project_id}",
        )
    return queued.id, queued.joined


async def page_urls(
    session: AsyncSession, project: Project, settings: Settings
) -> dict[str, uuid.UUID]:
    rows = await session.execute(
        select(Page.id, Page.locale, Page.path).where(Page.project_id == project.id)
    )
    return {normalize_url(public_url(project, settings, r.locale, r.path)): r.id for r in rows}


def match_rows(
    rows: list[dict[str, Any]], urls: dict[str, uuid.UUID]
) -> tuple[dict[tuple[Any, ...], list[float]], int]:
    """Sum API rows per (page_id, *other dimensions). Several URL variants (http/https, trailing
    slash) can map to one page, so rows are added up, never overwritten."""
    totals: dict[tuple[Any, ...], list[float]] = {}
    unmatched = 0
    for row in rows:
        url, *rest = row["keys"]
        page_id = urls.get(normalize_url(url))
        if page_id is None:
            unmatched += 1
            continue
        impressions = float(row.get("impressions", 0))
        entry = totals.setdefault((page_id, *rest), [0.0, 0.0, 0.0])
        entry[0] += float(row.get("clicks", 0))
        entry[1] += impressions
        entry[2] += float(row.get("position", 0)) * impressions
    return totals, unmatched


async def _upsert(session: AsyncSession, model: Any, keys: list[str], values: list[Any]) -> None:
    for i in range(0, len(values), UPSERT_CHUNK):
        stmt = insert(model).values(values[i : i + UPSERT_CHUNK])
        await session.execute(
            stmt.on_conflict_do_update(
                index_elements=keys,
                set_={k: stmt.excluded[k] for k in ("clicks", "impressions", "position_sum")},
            )
        )


async def _fetch_day(
    client: GscClient, site: str, day: date, urls: dict[str, uuid.UUID], project_id: uuid.UUID
) -> tuple[list[dict[str, Any]], int]:
    rows = await client.search_analytics(site, day, day, ["page"])
    totals, unmatched = match_rows(rows, urls)
    return [
        {
            "page_id": key[0],
            "day": day,
            "project_id": project_id,
            "clicks": round(v[0]),
            "impressions": round(v[1]),
            "position_sum": round(v[2], 2),
            "source": "gsc",
        }
        for key, v in totals.items()
    ], unmatched


async def _fetch_week(
    client: GscClient, site: str, week: date, urls: dict[str, uuid.UUID], project_id: uuid.UUID
) -> list[dict[str, Any]]:
    rows = await client.search_analytics(site, week, week + timedelta(days=6), ["page", "query"])
    totals, _ = match_rows(rows, urls)
    return [
        {
            "page_id": key[0],
            "week_start": week,
            "query": str(key[1]),
            "project_id": project_id,
            "clicks": round(v[0]),
            "impressions": round(v[1]),
            "position_sum": round(v[2], 2),
        }
        for key, v in totals.items()
    ]


async def ingest_project(
    db: Database,
    settings: Settings,
    box: SecretBox,
    http: httpx.AsyncClient,
    project_id: uuid.UUID,
    *,
    max_days: int = MAX_DAYS_PER_RUN,
) -> dict[str, Any]:
    """Pull every final day after the cursor. Returns {days, rows, unmatched, lastDay, behind}."""
    async with db.session() as session:
        project = await session.get(Project, project_id)
        if project is None or project.simulated:
            return {"skipped": True}
        credentials = await load_gsc_credentials(session, box, project_id)
        if credentials is None:
            return {"skipped": True}
        state = await session.get(IngestState, project_id)
        urls = await page_urls(session, project, settings)
        end = data_as_of(project)
        oldest = end - timedelta(days=RETENTION_DAYS - 1)
    cursor = state.last_day if state else None
    day = max(oldest, cursor + timedelta(days=1)) if cursor else oldest
    client = gsc_client(credentials, http)
    site = str(credentials["propertyUrl"])
    stats = {"days": 0, "rows": 0, "unmatched": 0}
    while day <= end and stats["days"] < max_days:
        # HTTP first, transaction second: no database connection is held while Google answers.
        daily, unmatched = await _fetch_day(client, site, day, urls, project_id)
        weekly: list[dict[str, Any]] = []
        if day.weekday() == 6:
            weekly = await _fetch_week(client, site, day - timedelta(days=6), urls, project_id)
        async with db.session() as session, session.begin():
            await _upsert(session, PageDaily, ["page_id", "day"], daily)
            await _upsert(session, PageQueryWeekly, ["page_id", "week_start", "query"], weekly)
            cursor_stmt = insert(IngestState).values(
                project_id=project_id, last_day=day, rows_total=len(daily)
            )
            await session.execute(
                cursor_stmt.on_conflict_do_update(
                    index_elements=["project_id"],
                    set_={
                        "last_day": func.greatest(IngestState.last_day, day),
                        "rows_total": IngestState.rows_total + len(daily),
                    },
                )
            )
        stats["days"] += 1
        stats["rows"] += len(daily)
        stats["unmatched"] += unmatched
        cursor = day
        day += timedelta(days=1)
    log.info("gsc_ingested", project_id=str(project_id), **stats)
    return {
        **stats,
        "lastDay": cursor.isoformat() if cursor else None,
        "behind": max(0, (end - cursor).days) if cursor else 0,
    }
