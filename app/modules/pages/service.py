"""Pages explorer: a compact list for the virtualised table, and a full detail view."""

import uuid
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import Field
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.db import Database
from app.core.errors import NotFound
from app.core.schemas import ApiModel
from app.modules.audits.models import DecayFinding, RefreshTask
from app.modules.indexing.models import IndexEvent, IndexNowSubmission, Inspection, PageIndex
from app.modules.pages.models import Page, PageRevision, PageStatus
from app.modules.projects.access import require_project
from app.modules.projects.service import data_as_of
from app.modules.publishing.service import live_path, public_url
from app.modules.search.models import PageDaily
from app.modules.templates.models import Template

MAX_LIST = 20_000


class PageFilters(ApiModel):
    status: PageStatus | None = None
    bucket: Literal["pass", "warn", "fail"] | None = None
    locale: str | None = None
    kind: Literal["page", "hub", "home"] | None = None
    template_id: uuid.UUID | None = None
    index_state: str | None = None
    gate: str | None = Field(default=None, max_length=40)
    q: str | None = Field(default=None, max_length=200)


class PageRow(ApiModel):
    id: uuid.UUID
    locale: str
    path: str
    kind: str
    status: str
    bucket: str
    score: int
    title: str
    template_id: uuid.UUID | None
    words: int
    unique_ratio: float
    depth: int | None
    inlinks: int
    pagerank: float
    index_state: str | None
    index_reason: str | None
    clicks28: int
    impressions28: int
    position28: float | None
    lastmod: str
    failing: list[str]


class PageList(ApiModel):
    total: int
    truncated: bool
    as_of: date
    rows: list[PageRow]


class LinkGraph(ApiModel):
    total: int = Field(description="All pages of this language; the graph may hold fewer")
    pages: list[uuid.UUID]
    links: list[tuple[int, int]] = Field(description="From and to, as positions in `pages`")


async def list_pages(
    db: Database, project_id: uuid.UUID, filters: PageFilters, user_id: uuid.UUID
) -> PageList:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        as_of = data_as_of(project)
        perf = (
            select(
                PageDaily.page_id,
                func.sum(PageDaily.clicks).label("clicks"),
                func.sum(PageDaily.impressions).label("impressions"),
                func.sum(PageDaily.position_sum).label("position_sum"),
            )
            .where(
                PageDaily.project_id == project.id,
                PageDaily.day > as_of - timedelta(days=28),
                PageDaily.day <= as_of,
            )
            .group_by(PageDaily.page_id)
            .subquery()
        )
        conditions = [Page.project_id == project.id]
        if filters.status:
            conditions.append(Page.status == filters.status)
        else:
            conditions.append(Page.status != PageStatus.GONE)
        if filters.bucket:
            conditions.append(Page.bucket == filters.bucket)
        if filters.locale:
            conditions.append(Page.locale == filters.locale)
        if filters.kind:
            conditions.append(Page.kind == filters.kind)
        if filters.template_id:
            conditions.append(Page.template_id == filters.template_id)
        if filters.index_state:
            if filters.index_state == "none":
                conditions.append(PageIndex.state.is_(None))
            else:
                conditions.append(PageIndex.state == filters.index_state)
        if filters.gate:
            conditions.append(
                Page.quality["gates"].contains([{"gate": filters.gate, "status": "fail"}])
                | Page.quality["gates"].contains([{"gate": filters.gate, "status": "warn"}])
            )
        if filters.q:
            like = f"%{filters.q.strip()}%"
            conditions.append(or_(Page.path.ilike(like), Page.title.ilike(like)))
        query = (
            select(
                Page,
                PageIndex.state,
                PageIndex.reason,
                perf.c.clicks,
                perf.c.impressions,
                perf.c.position_sum,
            )
            .outerjoin(PageIndex, PageIndex.page_id == Page.id)
            .outerjoin(perf, perf.c.page_id == Page.id)
            .where(and_(*conditions))
            .order_by(Page.kind.desc(), Page.path, Page.locale)
            .limit(MAX_LIST + 1)
        )
        result = (await session.execute(query)).all()
    rows = []
    for page, state, reason, clicks, impressions, position_sum in result[:MAX_LIST]:
        gates = (page.quality or {}).get("gates", [])
        rows.append(
            PageRow(
                id=page.id,
                locale=page.locale,
                path=page.path,
                kind=page.kind,
                status=page.status.value,
                bucket=page.bucket,
                score=page.quality_score,
                title=page.title,
                template_id=page.template_id,
                words=page.words,
                unique_ratio=page.unique_ratio,
                depth=page.depth,
                inlinks=page.inlinks,
                pagerank=round(page.pagerank, 6),
                index_state=state.value if state else None,
                index_reason=reason,
                clicks28=int(clicks or 0),
                impressions28=int(impressions or 0),
                position28=round(float(position_sum) / impressions, 1) if impressions else None,
                lastmod=page.lastmod.isoformat(),
                failing=[g["gate"] for g in gates if g.get("status") == "fail"],
            )
        )
    return PageList(total=len(rows), truncated=len(result) > MAX_LIST, as_of=as_of, rows=rows)


async def link_graph(
    db: Database, project_id: uuid.UUID, user_id: uuid.UUID, locale: str, limit: int
) -> LinkGraph:
    """Internal links between the pages of one language, the best linked pages first."""
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        conditions = (
            Page.project_id == project.id,
            Page.locale == locale,
            Page.status != PageStatus.GONE,
        )
        total = await session.scalar(select(func.count()).select_from(Page).where(*conditions))
        rows = (
            await session.execute(
                select(Page.id, Page.path, Page.links_out)
                .where(*conditions)
                .order_by(Page.pagerank.desc(), Page.path)
                .limit(limit)
            )
        ).all()
    position = {path: index for index, (_, path, _) in enumerate(rows)}
    return LinkGraph(
        total=total or 0,
        pages=[page_id for page_id, _, _ in rows],
        links=[
            (index, position[path])
            for index, (_, _, links_out) in enumerate(rows)
            for path in links_out
            if path in position
        ],
    )


async def _links_in(
    session: AsyncSession, project_id: uuid.UUID, locale: str, path: str
) -> list[dict[str, Any]]:
    rows = (
        await session.execute(
            select(Page.id, Page.path, Page.title, Page.kind, Page.status)
            .where(
                Page.project_id == project_id,
                Page.locale == locale,
                Page.status != PageStatus.GONE,
                Page.links_out.contains([path]),
            )
            .order_by(Page.kind.desc(), Page.path)
            .limit(300)
        )
    ).all()
    return [
        {"id": str(r[0]), "path": r[1], "title": r[2], "kind": r[3], "status": r[4].value}
        for r in rows
    ]


async def _links_out(
    session: AsyncSession, project_id: uuid.UUID, locale: str, paths: list[str]
) -> list[dict[str, Any]]:
    if not paths:
        return []
    found = {
        r[1]: r
        for r in (
            await session.execute(
                select(Page.id, Page.path, Page.title, Page.kind, Page.status).where(
                    Page.project_id == project_id, Page.locale == locale, Page.path.in_(paths)
                )
            )
        ).all()
    }
    out = []
    for path in paths:
        row = found.get(path)
        out.append(
            {
                "id": str(row[0]) if row else None,
                "path": path,
                "title": row[2] if row else None,
                "kind": row[3] if row else None,
                "status": row[4].value if row else "missing",
            }
        )
    return out


async def performance_series(
    session: AsyncSession, page_id: uuid.UUID, start: date, end: date
) -> list[dict[str, Any]]:
    rows = (
        await session.execute(
            select(PageDaily.day, PageDaily.clicks, PageDaily.impressions, PageDaily.position_sum)
            .where(PageDaily.page_id == page_id, PageDaily.day >= start, PageDaily.day <= end)
            .order_by(PageDaily.day)
        )
    ).all()
    return [
        {
            "day": r[0].isoformat(),
            "clicks": r[1],
            "impressions": r[2],
            "ctr": round(r[1] / r[2], 4) if r[2] else 0.0,
            "position": round(r[3] / r[2], 2) if r[2] else None,
        }
        for r in rows
    ]


async def page_detail(
    db: Database, settings: Settings, page_id: uuid.UUID, user_id: uuid.UUID
) -> dict[str, Any]:
    async with db.session() as session:
        page = await session.get(Page, page_id)
        if page is None:
            raise NotFound("Page")
        project, _ = await require_project(session, page.project_id, user_id)
        template_name = None
        if page.template_id:
            template_name = await session.scalar(
                select(Template.name).where(Template.id == page.template_id)
            )
        state = await session.get(PageIndex, page.id)
        events = (
            await session.execute(
                select(IndexEvent)
                .where(IndexEvent.page_id == page.id)
                .order_by(IndexEvent.occurred_at, IndexEvent.id)
            )
        ).scalars()
        submissions = (
            await session.execute(
                select(IndexNowSubmission)
                .where(IndexNowSubmission.page_id == page.id)
                .order_by(IndexNowSubmission.created_at.desc())
                .limit(20)
            )
        ).scalars()
        inspections = (
            await session.execute(
                select(Inspection)
                .where(Inspection.page_id == page.id)
                .order_by(Inspection.created_at.desc())
                .limit(20)
            )
        ).scalars()
        revisions = (
            await session.execute(
                select(PageRevision.revision, PageRevision.content_hash, PageRevision.created_at)
                .where(PageRevision.page_id == page.id)
                .order_by(PageRevision.revision.desc())
                .limit(20)
            )
        ).all()
        as_of = data_as_of(project)
        series = await performance_series(session, page.id, as_of - timedelta(days=364), as_of)
        links_in = await _links_in(session, project.id, page.locale, page.path)
        links_out = await _links_out(session, project.id, page.locale, list(page.links_out or []))
        alternates = (
            await session.execute(
                select(Page.id, Page.locale, Page.status).where(
                    Page.project_id == project.id, Page.path == page.path, Page.id != page.id
                )
            )
        ).all()
        finding = await session.scalar(
            select(DecayFinding)
            .where(DecayFinding.page_id == page.id)
            .order_by(DecayFinding.created_at.desc())
            .limit(1)
        )
        task = await session.scalar(
            select(RefreshTask)
            .where(RefreshTask.page_id == page.id)
            .order_by(RefreshTask.created_at.desc())
            .limit(1)
        )
        event_list = [
            {
                "from": e.from_state,
                "to": e.to_state,
                "reason": e.reason,
                "source": e.source,
                "at": e.occurred_at.isoformat(),
            }
            for e in events
        ]
        submission_list = [
            {
                "id": s.id,
                "url": s.url,
                "provider": s.provider,
                "status": s.status,
                "httpStatus": s.http_status,
                "at": s.created_at.isoformat(),
            }
            for s in submissions
        ]
        inspection_list = [
            {
                "id": i.id,
                "status": i.status,
                "verdict": i.verdict,
                "coverageState": i.coverage_state,
                "priority": i.priority_reason,
                "at": i.created_at.isoformat(),
            }
            for i in inspections
        ]
    return {
        "id": str(page.id),
        "projectId": str(project.id),
        "templateId": str(page.template_id) if page.template_id else None,
        "templateName": template_name,
        "locale": page.locale,
        "path": page.path,
        "kind": page.kind,
        "status": page.status.value,
        "title": page.title,
        "keyword": page.keyword,
        "revision": page.revision,
        "contentHash": page.content_hash,
        "content": page.content,
        "quality": page.quality,
        "score": page.quality_score,
        "bucket": page.bucket,
        "words": page.words,
        "uniqueRatio": page.unique_ratio,
        "depth": page.depth,
        "inlinks": page.inlinks,
        "pagerank": page.pagerank,
        "lastmod": page.lastmod.isoformat(),
        "publishedAt": page.published_at.isoformat() if page.published_at else None,
        "firstPublishedAt": (
            page.first_published_at.isoformat() if page.first_published_at else None
        ),
        "livePath": live_path(project, page.locale, page.path)
        if page.status in (PageStatus.PUBLISHED, PageStatus.HELD)
        else None,
        "canonical": public_url(project, settings, page.locale, page.path),
        "robots": "index,follow" if page.status == PageStatus.PUBLISHED else "noindex,follow",
        "alternates": [{"id": str(a[0]), "locale": a[1], "status": a[2].value} for a in alternates],
        "linksIn": links_in,
        "linksOut": links_out,
        "index": {
            "state": state.state.value if state else None,
            "reason": state.reason if state else None,
            "verdict": state.verdict if state else None,
            "discoveredAt": _iso(state.discovered_at) if state else None,
            "submittedAt": _iso(state.submitted_at) if state else None,
            "crawledAt": _iso(state.crawled_at) if state else None,
            "indexedAt": _iso(state.indexed_at) if state else None,
            "lastInspectedAt": _iso(state.last_inspected_at) if state else None,
        },
        "events": event_list,
        "submissions": submission_list,
        "inspections": inspection_list,
        "revisions": [
            {"revision": r[0], "contentHash": r[1], "at": r[2].isoformat()} for r in revisions
        ],
        "performance": {"asOf": as_of.isoformat(), "series": series},
        "decay": (
            {
                "findingId": str(finding.id),
                "diagnosis": finding.diagnosis,
                "lostClicksMonth": finding.lost_clicks_month,
                "confidence": finding.confidence,
            }
            if finding
            else None
        ),
        "task": (
            {"id": str(task.id), "status": task.status.value, "diagnosis": task.diagnosis}
            if task
            else None
        ),
    }


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None
