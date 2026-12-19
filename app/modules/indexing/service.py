"""Indexing workflows: IndexNow submissions, URL Inspection scheduling, sitemap submission and
indexation metrics."""

import uuid
from datetime import datetime, timedelta
from typing import Any

import httpx
import numpy as np
import structlog
from pydantic import Field
from sqlalchemy import and_, case, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import metrics, realtime
from app.core.config import Settings
from app.core.crypto import SecretBox
from app.core.db import Database
from app.core.errors import AppError, NotFound
from app.core.schemas import ApiModel
from app.modules.indexing import quota
from app.modules.indexing.clients import INDEXNOW_MAX_URLS, GscError, IndexNowError
from app.modules.indexing.models import (
    IndexNowSubmission,
    IndexState,
    Inspection,
    PageIndex,
    SitemapSubmission,
)
from app.modules.indexing.providers import (
    gsc_client,
    indexnow_provider,
    inspection_provider,
)
from app.modules.indexing.states import ensure_discovered, transition
from app.modules.pages.models import Page, PageStatus
from app.modules.projects.access import require_project
from app.modules.projects.models import Project, Role
from app.modules.projects.service import load_gsc_credentials
from app.modules.publishing.service import public_url, sitemap_index_url
from app.modules.templates.models import Template

log = structlog.get_logger("indexing")

# A submission still "queued" after this long belongs to a process that died mid-request.
STALE_QUEUED = timedelta(minutes=30)


def limits(settings: Settings) -> quota.QuotaLimits:
    return quota.QuotaLimits(settings.inspection_daily_quota, settings.inspection_minute_quota)


# ---------------------------------------------------------------------------------------------
# IndexNow


class IndexNowIn(ApiModel):
    page_ids: list[uuid.UUID] | None = Field(default=None, max_length=50_000)


class IndexNowOut(ApiModel):
    provider: str
    candidates: int
    new: int
    duplicates: int
    sent: int
    failed: int
    batches: int
    messages: list[str]


async def submit_indexnow(
    db: Database,
    settings: Settings,
    http: httpx.AsyncClient,
    project_id: uuid.UUID,
    page_ids: list[uuid.UUID] | None = None,
    user_id: uuid.UUID | None = None,
) -> IndexNowOut:
    """Submit live, indexable URLs whose current content was not submitted before.

    Dedupe is enforced by the unique key (project, url, content_hash): only rows this call
    inserted (or took over after a failed attempt) are sent. Twenty concurrent calls with the same
    500 URLs therefore send each URL exactly once, and a failed batch is retried next time.
    """
    async with db.session() as session, session.begin():
        if user_id is not None:
            project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        else:
            found = await session.get(Project, project_id)
            if found is None:
                raise NotFound("Project")
            project = found
        provider = indexnow_provider(project, settings, http)
        now = project.now()
        await ensure_discovered(session, project.id, now)
        query = select(Page.id, Page.locale, Page.path, Page.content_hash).where(
            Page.project_id == project.id, Page.status == PageStatus.PUBLISHED
        )
        if page_ids is not None:
            query = query.where(Page.id.in_(page_ids))
        pages = (await session.execute(query)).all()
        batch_id = uuid.uuid4()
        values = [
            {
                "project_id": project.id,
                "page_id": pid,
                "url": public_url(project, settings, locale, path),
                "content_hash": chash,
                "batch_id": batch_id,
                "provider": provider.name,
                "status": "queued",
                "created_at": now,
            }
            for pid, locale, path, chash in pages
        ]
        inserted: list[tuple[int, str, uuid.UUID | None]] = []
        for start in range(0, len(values), 2000):
            part = values[start : start + 2000]
            stmt = insert(IndexNowSubmission).values(part)
            result = await session.execute(
                stmt.on_conflict_do_update(
                    index_elements=["project_id", "url", "content_hash"],
                    set_={
                        "status": "queued",
                        "batch_id": stmt.excluded.batch_id,
                        "created_at": stmt.excluded.created_at,
                    },
                    # Only take over a row whose last attempt failed, or one left "queued" by a
                    # crashed process. A row that was sent (or is being sent) returns nothing.
                    where=or_(
                        IndexNowSubmission.status == "failed",
                        and_(
                            IndexNowSubmission.status == "queued",
                            IndexNowSubmission.created_at < now - STALE_QUEUED,
                        ),
                    ),
                ).returning(
                    IndexNowSubmission.id, IndexNowSubmission.url, IndexNowSubmission.page_id
                )
            )
            inserted.extend((r[0], r[1], r[2]) for r in result.all())
        host = (project.domain or "").lower()
        key = project.indexnow_key or ""
        key_location = f"https://{host}/{key}.txt" if host else ""

    sent = failed = batches = 0
    messages: list[str] = []
    outcomes: list[tuple[list[int], str, int | None, int, str]] = []
    for start in range(0, len(inserted), INDEXNOW_MAX_URLS):
        chunk = inserted[start : start + INDEXNOW_MAX_URLS]
        urls = [u for _, u, _ in chunk]
        batches += 1
        try:
            answer = await provider.submit(host, key, key_location, urls)
        except IndexNowError as exc:
            outcomes.append(([i for i, _, _ in chunk], "failed", None, 0, str(exc)))
            failed += len(chunk)
            messages.append(str(exc))
            continue
        ok = answer.outcome in ("ok", "accepted")
        status = "sent" if ok else "failed"
        outcomes.append(
            ([i for i, _, _ in chunk], status, answer.http_status, answer.attempts, answer.message)
        )
        sent += len(chunk) if ok else 0
        failed += 0 if ok else len(chunk)
        messages.append(answer.message)
        metrics.INDEXNOW_URLS.labels(provider.name, status).inc(len(chunk))

    async with db.session() as session, session.begin():
        now = (await session.get(Project, project_id)).now()  # type: ignore[union-attr]
        for ids, status, http_status, attempts, message in outcomes:
            await session.execute(
                update(IndexNowSubmission)
                .where(IndexNowSubmission.id.in_(ids))
                .values(
                    status=status,
                    http_status=http_status,
                    attempts=attempts,
                    error=None if status == "sent" else message[:500],
                    sent_at=now,
                )
            )
        failed_ids = {i for ids, status, *_ in outcomes if status != "sent" for i in ids}
        ok_pages = [pid for sid, _, pid in inserted if pid is not None and sid not in failed_ids]
        if ok_pages:
            rows = (
                await session.execute(
                    select(PageIndex).where(PageIndex.page_id.in_(ok_pages)).with_for_update()
                )
            ).scalars()
            for row in rows:
                event = transition(
                    row, IndexState.SUBMITTED, reason="IndexNow", source="indexnow", at=now
                )
                if event is not None:
                    session.add(event)
        if inserted:
            await realtime.publish(
                session,
                realtime.project_message(
                    project_id, {"type": "indexing.submitted", "sent": sent, "failed": failed}
                ),
            )
    return IndexNowOut(
        provider=provider.name,
        candidates=len(values),
        new=len(inserted),
        duplicates=len(values) - len(inserted),
        sent=sent,
        failed=failed,
        batches=batches,
        messages=messages[:5],
    )


# ---------------------------------------------------------------------------------------------
# URL Inspection


class InspectIn(ApiModel):
    page_ids: list[uuid.UUID] = Field(min_length=1, max_length=500)


class InspectOut(ApiModel):
    provider: str
    done: int
    deferred: int
    errors: int
    results: list[dict[str, Any]]


class QuotaIn(ApiModel):
    remaining: int = Field(ge=0, le=2000)


def _state_from_result(result: dict[str, Any]) -> tuple[IndexState | None, str | None]:
    coverage = result.get("coverageState")
    if result.get("verdict") == "PASS":
        return IndexState.INDEXED, coverage
    if result.get("lastCrawlTime"):
        return IndexState.EXCLUDED, coverage
    if coverage:
        return IndexState.EXCLUDED, coverage
    return None, None


async def inspect_pages(
    db: Database,
    settings: Settings,
    box: SecretBox,
    http: httpx.AsyncClient,
    project_id: uuid.UUID,
    page_ids: list[uuid.UUID],
    *,
    user_id: uuid.UUID | None = None,
    priority: str = "manual",
) -> InspectOut:
    """Inspect pages one by one; each takes one unit from the atomic quota ledger first.
    Pages that do not get a unit are recorded as `deferred` (retried by the scheduler)."""
    async with db.session() as session:
        if user_id is not None:
            project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        else:
            found = await session.get(Project, project_id)
            if found is None:
                raise NotFound("Project")
            project = found
        credentials = (
            None if project.simulated else await load_gsc_credentials(session, box, project.id)
        )
        provider = inspection_provider(project, credentials, http)
    done = deferred = errors = 0
    results: list[dict[str, Any]] = []
    for page_id in page_ids:
        async with db.session() as session, session.begin():
            page = await session.get(Page, page_id)
            if page is None or page.project_id != project.id:
                continue
            now = project.now()
            granted = await quota.acquire(
                session, project.id, quota.INSPECTION_API, 1, now, limits(settings)
            )
            if not granted:
                session.add(
                    Inspection(
                        project_id=project.id,
                        page_id=page.id,
                        status="deferred",
                        provider=provider.name,
                        priority_reason=priority,
                        created_at=now,
                    )
                )
                deferred += 1
                metrics.INSPECTIONS.labels(provider.name, "deferred").inc()
                results.append({"pageId": str(page.id), "status": "deferred"})
                continue
            state_row = await session.get(PageIndex, page.id)
            url = public_url(project, settings, page.locale, page.path)
            locale, chash = page.locale, page.content_hash
        try:
            result = await provider.inspect(
                url,
                locale,
                state_row.state.value if state_row else None,
                state_row.reason if state_row else None,
            )
            status = "done"
        except GscError as exc:
            result, status = {"error": str(exc), "httpStatus": exc.status}, "error"
        async with db.session() as session, session.begin():
            now = project.now()
            session.add(
                Inspection(
                    project_id=project.id,
                    page_id=page_id,
                    status=status,
                    provider=provider.name,
                    priority_reason=priority,
                    verdict=result.get("verdict"),
                    coverage_state=result.get("coverageState"),
                    result=result,
                    created_at=now,
                )
            )
            row = await session.get(PageIndex, page_id, with_for_update=True)
            if row is not None and status == "done":
                row.last_inspected_at = now
                row.last_inspected_hash = chash
                row.verdict = result.get("verdict")
                if not project.simulated:
                    target, reason = _state_from_result(result)
                    if target is not None:
                        event = transition(row, target, reason=reason, source="inspection", at=now)
                        if event is not None:
                            session.add(event)
        if status == "done":
            done += 1
        else:
            errors += 1
        metrics.INSPECTIONS.labels(provider.name, status).inc()
        results.append({"pageId": str(page_id), "status": status, **_brief(result)})
    return InspectOut(
        provider=provider.name, done=done, deferred=deferred, errors=errors, results=results
    )


def _brief(result: dict[str, Any]) -> dict[str, Any]:
    return {k: result.get(k) for k in ("verdict", "coverageState") if result.get(k) is not None}


async def inspection_candidates(
    session: AsyncSession, project: Project, budget: int
) -> list[tuple[uuid.UUID, str]]:
    """Priority: new (never inspected) > changed (content differs from the inspected version)
    > high value and not indexed > stale (not inspected for 30 days)."""
    if budget <= 0:
        return []
    now = project.now()
    stale_before = now - timedelta(days=30)
    reason = case(
        (PageIndex.last_inspected_at.is_(None), "new"),
        (PageIndex.last_inspected_hash != Page.content_hash, "changed"),
        (
            and_(Page.value_score >= 0.7, PageIndex.state != IndexState.INDEXED),
            "high_value",
        ),
        else_="stale",
    )
    rank = case(
        (PageIndex.last_inspected_at.is_(None), 0),
        (PageIndex.last_inspected_hash != Page.content_hash, 1),
        (and_(Page.value_score >= 0.7, PageIndex.state != IndexState.INDEXED), 2),
        else_=3,
    )
    rows = (
        await session.execute(
            select(Page.id, reason)
            .join(PageIndex, PageIndex.page_id == Page.id)
            .where(
                Page.project_id == project.id,
                Page.status == PageStatus.PUBLISHED,
                or_(
                    PageIndex.last_inspected_at.is_(None),
                    PageIndex.last_inspected_hash != Page.content_hash,
                    and_(Page.value_score >= 0.7, PageIndex.state != IndexState.INDEXED),
                    PageIndex.last_inspected_at < stale_before,
                ),
            )
            .order_by(rank, Page.value_score.desc(), Page.path)
            .limit(budget)
        )
    ).all()
    return [(r[0], r[1]) for r in rows]


async def run_inspection_scheduler(
    db: Database,
    settings: Settings,
    box: SecretBox,
    http: httpx.AsyncClient,
    project_id: uuid.UUID,
    max_per_run: int = 200,
) -> dict[str, int]:
    async with db.session() as session:
        project = await session.get(Project, project_id)
        if project is None:
            return {}
        if not project.simulated and await load_gsc_credentials(session, box, project.id) is None:
            return {"skipped": 1}
        state = await quota.status(
            session, project.id, quota.INSPECTION_API, project.now(), limits(settings)
        )
        budget = min(max_per_run, int(state["dayRemaining"]))  # type: ignore[call-overload]
        candidates = await inspection_candidates(session, project, budget)
    totals = {"done": 0, "deferred": 0, "errors": 0}
    by_reason: dict[str, list[uuid.UUID]] = {}
    for page_id, why in candidates:
        by_reason.setdefault(why, []).append(page_id)
    for why, ids in by_reason.items():
        out = await inspect_pages(db, settings, box, http, project_id, ids, priority=why)
        totals["done"] += out.done
        totals["deferred"] += out.deferred
        totals["errors"] += out.errors
    return totals


async def set_quota_remaining(
    db: Database, settings: Settings, project_id: uuid.UUID, remaining: int, user_id: uuid.UUID
) -> dict[str, object]:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        if not project.simulated:
            raise AppError("REAL_QUOTA", "Quota can only be adjusted on simulated projects", 409)
        now = project.now()
        await quota.set_remaining(
            session, project.id, quota.INSPECTION_API, remaining, now, limits(settings)
        )
        return await quota.status(session, project.id, quota.INSPECTION_API, now, limits(settings))


# ---------------------------------------------------------------------------------------------
# Sitemaps


async def submit_sitemap(
    db: Database,
    settings: Settings,
    box: SecretBox,
    http: httpx.AsyncClient,
    project_id: uuid.UUID,
    user_id: uuid.UUID,
) -> dict[str, Any]:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        url = sitemap_index_url(project, settings)
        if project.simulated:
            provider, status, http_status = "simulated", "ok", 200
        else:
            credentials = await load_gsc_credentials(session, box, project.id)
            if credentials is None:
                raise AppError("GSC_NOT_CONNECTED", "Connect Search Console first", 409)
            provider = "gsc"
            try:
                await gsc_client(credentials, http).submit_sitemap(credentials["propertyUrl"], url)
                status, http_status = "ok", 200
            except GscError as exc:
                status, http_status = "failed", exc.status
        session.add(
            SitemapSubmission(
                project_id=project.id,
                sitemap_url=url,
                provider=provider,
                status=status,
                http_status=http_status,
            )
        )
    return {"sitemapUrl": url, "provider": provider, "status": status, "httpStatus": http_status}


# ---------------------------------------------------------------------------------------------
# Metrics


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.array(values), q)), 1)


TTI_BUCKETS = [(0, 1), (1, 3), (3, 7), (7, 14), (14, 28), (28, 10_000)]


async def summary(
    db: Database, settings: Settings, project_id: uuid.UUID, user_id: uuid.UUID
) -> dict[str, Any]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        live = (
            Page.project_id == project.id,
            Page.status.in_([PageStatus.PUBLISHED, PageStatus.HELD]),
        )
        # Held pages carry noindex: rates are measured over the pages that were submitted.
        published = (Page.project_id == project.id, Page.status == PageStatus.PUBLISHED)
        funnel_rows = (
            await session.execute(
                select(PageIndex.state, func.count())
                .join(Page, Page.id == PageIndex.page_id)
                .where(*live)
                .group_by(PageIndex.state)
            )
        ).all()
        counts = {s.value: 0 for s in IndexState}
        for state, n in funnel_rows:
            counts[state.value] = int(n)
        live_total = int(
            await session.scalar(select(func.count()).select_from(Page).where(*live)) or 0
        )
        indexable = int(
            await session.scalar(select(func.count()).select_from(Page).where(*published)) or 0
        )
        ever = (
            await session.execute(
                select(
                    func.count(PageIndex.submitted_at),
                    func.count().filter(
                        or_(PageIndex.crawled_at.is_not(None), PageIndex.indexed_at.is_not(None))
                    ),
                )
                .join(Page, Page.id == PageIndex.page_id)
                .where(*live)
            )
        ).one()
        reached = {
            "live": live_total,
            "discovered": sum(counts.values()),
            "submitted": int(ever[0]),
            "crawled": int(ever[1]),
            "indexed": counts["indexed"],
        }
        by_template = (
            await session.execute(
                select(
                    Template.name,  # null for hub pages, which belong to no template
                    func.count(),
                    func.count().filter(PageIndex.state == IndexState.INDEXED),
                )
                .select_from(Page)
                .outerjoin(Template, Template.id == Page.template_id)
                .outerjoin(PageIndex, PageIndex.page_id == Page.id)
                .where(*published)
                .group_by(Template.id, Template.name)
                .order_by(Template.name.nulls_last())
            )
        ).all()
        by_bucket = (
            await session.execute(
                select(
                    Page.bucket,
                    func.count(),
                    func.count().filter(PageIndex.state == IndexState.INDEXED),
                )
                .outerjoin(PageIndex, PageIndex.page_id == Page.id)
                .where(*published)
                .group_by(Page.bucket)
            )
        ).all()
        reasons = (
            await session.execute(
                select(PageIndex.state, PageIndex.reason, func.count())
                .join(Page, Page.id == PageIndex.page_id)
                .where(*live, PageIndex.state.in_([IndexState.EXCLUDED, IndexState.CRAWLED]))
                .group_by(PageIndex.state, PageIndex.reason)
                .order_by(func.count().desc())
            )
        ).all()
        tti_rows = (
            await session.execute(
                select(
                    func.extract("epoch", PageIndex.indexed_at - Page.first_published_at) / 86400.0
                )
                .join(Page, Page.id == PageIndex.page_id)
                .where(
                    *live,
                    PageIndex.indexed_at.is_not(None),
                    Page.first_published_at.is_not(None),
                )
            )
        ).all()
        tti = [max(0.0, float(r[0])) for r in tti_rows if r[0] is not None]
        submissions = (
            await session.execute(
                select(IndexNowSubmission.status, func.count())
                .where(IndexNowSubmission.project_id == project.id)
                .group_by(IndexNowSubmission.status)
            )
        ).all()
        last_sitemap = await session.scalar(
            select(SitemapSubmission)
            .where(SitemapSubmission.project_id == project.id)
            .order_by(SitemapSubmission.created_at.desc())
            .limit(1)
        )
        quota_state = await quota.status(
            session, project.id, quota.INSPECTION_API, project.now(), limits(settings)
        )
        deferred = int(
            await session.scalar(
                select(func.count())
                .select_from(Inspection)
                .where(
                    Inspection.project_id == project.id,
                    Inspection.status == "deferred",
                    Inspection.created_at >= project.now() - timedelta(days=1),
                )
            )
            or 0
        )
    histogram = [
        {
            "label": f"{lo}-{hi}d" if hi < 10_000 else f"{lo}d+",
            "count": sum(1 for v in tti if lo <= v < hi),
        }
        for lo, hi in TTI_BUCKETS
    ]
    return {
        "simulated": project.simulated,
        "provider": "simulated" if project.simulated else "live",
        "liveIndexable": indexable,
        "states": counts,
        "funnel": reached,
        "indexationRate": round(counts["indexed"] / indexable, 4) if indexable else 0.0,
        "byTemplate": [
            {
                "template": r[0],
                "pages": int(r[1]),
                "indexed": int(r[2]),
                "rate": round(int(r[2]) / int(r[1]), 4) if r[1] else 0.0,
            }
            for r in by_template
        ],
        "byBucket": [
            {
                "bucket": r[0],
                "pages": int(r[1]),
                "indexed": int(r[2]),
                "rate": round(int(r[2]) / int(r[1]), 4) if r[1] else 0.0,
            }
            for r in by_bucket
        ],
        "coverage": [
            {"state": r[0].value, "reason": r[1] or "Unknown", "count": int(r[2])} for r in reasons
        ],
        "timeToIndex": {
            "count": len(tti),
            "medianDays": _percentile(tti, 50),
            "p90Days": _percentile(tti, 90),
            "histogram": histogram,
        },
        "submissions": {str(r[0]): int(r[1]) for r in submissions},
        "lastSitemap": (
            {
                "url": last_sitemap.sitemap_url,
                "status": last_sitemap.status,
                "provider": last_sitemap.provider,
                "at": last_sitemap.created_at.isoformat(),
            }
            if last_sitemap
            else None
        ),
        "quota": {**quota_state, "deferredToday": deferred},
        "sitemapUrl": sitemap_index_url(project, settings),
    }


async def submissions_log(
    db: Database,
    project_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    status: str | None,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        conditions = [IndexNowSubmission.project_id == project.id]
        if status:
            conditions.append(IndexNowSubmission.status == status)
        total = int(
            await session.scalar(
                select(func.count()).select_from(IndexNowSubmission).where(*conditions)
            )
            or 0
        )
        rows = (
            await session.execute(
                select(IndexNowSubmission)
                .where(*conditions)
                .order_by(IndexNowSubmission.created_at.desc(), IndexNowSubmission.id.desc())
                .offset(offset)
                .limit(limit)
            )
        ).scalars()
        items = [
            {
                "id": s.id,
                "pageId": str(s.page_id) if s.page_id else None,
                "url": s.url,
                "contentHash": s.content_hash[:12],
                "batchId": str(s.batch_id),
                "provider": s.provider,
                "status": s.status,
                "httpStatus": s.http_status,
                "attempts": s.attempts,
                "error": s.error,
                "createdAt": s.created_at.isoformat(),
                "sentAt": s.sent_at.isoformat() if s.sent_at else None,
            }
            for s in rows
        ]
        inspections = (
            await session.execute(
                select(Inspection, Page.path, Page.locale)
                .join(Page, Page.id == Inspection.page_id)
                .where(Inspection.project_id == project.id)
                .order_by(Inspection.created_at.desc(), Inspection.id.desc())
                .limit(50)
            )
        ).all()
    return {
        "total": total,
        "items": items,
        "inspections": [
            {
                "id": i.id,
                "pageId": str(i.page_id),
                "path": path,
                "locale": locale,
                "status": i.status,
                "provider": i.provider,
                "priority": i.priority_reason,
                "verdict": i.verdict,
                "coverageState": i.coverage_state,
                "createdAt": i.created_at.isoformat(),
            }
            for i, path, locale in inspections
        ],
    }


async def project_now(session: AsyncSession, project_id: uuid.UUID) -> datetime:
    project = await session.get(Project, project_id)
    if project is None:
        raise NotFound("Project")
    return project.now()
