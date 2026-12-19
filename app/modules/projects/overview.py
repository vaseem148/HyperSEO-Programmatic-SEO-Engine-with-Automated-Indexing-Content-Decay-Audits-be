"""The dashboard overview: page statuses, indexation funnel, clicks trend and top decay alerts."""

import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select

from app.core.config import Settings
from app.core.db import Database
from app.modules.audits.service import list_findings
from app.modules.indexing.service import summary as indexing_summary
from app.modules.pages.models import Page
from app.modules.projects.access import require_project
from app.modules.projects.service import data_as_of
from app.modules.search.models import PageDaily


async def overview(
    db: Database, settings: Settings, project_id: uuid.UUID, user_id: uuid.UUID
) -> dict[str, Any]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        status_rows = (
            await session.execute(
                select(Page.status, Page.bucket, func.count())
                .where(Page.project_id == project.id)
                .group_by(Page.status, Page.bucket)
            )
        ).all()
        end = data_as_of(project)
        start = end - timedelta(days=179)
        trend_rows = (
            await session.execute(
                select(
                    PageDaily.day,
                    func.sum(PageDaily.clicks),
                    func.sum(PageDaily.impressions),
                    func.sum(PageDaily.position_sum),
                )
                .where(
                    PageDaily.project_id == project.id,
                    PageDaily.day >= start,
                    PageDaily.day <= end,
                )
                .group_by(PageDaily.day)
                .order_by(PageDaily.day)
            )
        ).all()
        sim = dict(project.sim or {})
        today = project.today()
        offset = project.clock_offset_days
    statuses: dict[str, int] = {}
    buckets: dict[str, int] = {}
    for status, bucket, n in status_rows:
        statuses[status.value] = statuses.get(status.value, 0) + int(n)
        if status.value != "gone":
            buckets[bucket] = buckets.get(bucket, 0) + int(n)
    trend: list[dict[str, Any]] = [
        {
            "day": day.isoformat(),
            "clicks": int(clicks or 0),
            "impressions": int(impressions or 0),
            "position": round(float(pos) / impressions, 2) if impressions else None,
        }
        for day, clicks, impressions, pos in trend_rows
    ]
    last28 = sum(t["clicks"] for t in trend[-28:])
    prev28 = sum(t["clicks"] for t in trend[-56:-28])
    indexing = await indexing_summary(db, settings, project_id, user_id)
    findings = await list_findings(db, project_id, user_id)
    return {
        "simulated": project.simulated,
        "clock": {
            "today": today.isoformat(),
            "offsetDays": offset,
            "dataThrough": end.isoformat(),
            "metricsThrough": sim.get("metricsThrough"),
        },
        "pages": {"byStatus": statuses, "byBucket": buckets, "total": sum(statuses.values())},
        "indexing": {
            "funnel": indexing["funnel"],
            "states": indexing["states"],
            "indexationRate": indexing["indexationRate"],
            "timeToIndex": indexing["timeToIndex"],
            "quota": indexing["quota"],
        },
        "traffic": {
            "trend": trend,
            "clicks28": last28,
            "clicksPrev28": prev28,
            "change": round(last28 / prev28 - 1, 4) if prev28 else None,
        },
        "decay": {
            "audit": findings["audit"],
            "top": findings["findings"][:5],
            "count": len(findings["findings"]),
        },
    }
