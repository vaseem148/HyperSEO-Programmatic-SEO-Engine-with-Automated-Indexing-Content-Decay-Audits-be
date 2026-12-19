"""Per-URL index state machine: discovered -> submitted -> crawled -> indexed | excluded.

Every change is validated against `TRANSITIONS` and written to `index_events`, so each page has a
complete timeline (what happened, when, why and from which source).
"""

import uuid
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.indexing.models import TRANSITIONS, IndexEvent, IndexState, PageIndex

TIMESTAMP_FIELD = {
    IndexState.DISCOVERED: "discovered_at",
    IndexState.SUBMITTED: "submitted_at",
    IndexState.CRAWLED: "crawled_at",
    IndexState.INDEXED: "indexed_at",
    IndexState.EXCLUDED: "excluded_at",
}


def can_move(current: IndexState, target: IndexState) -> bool:
    return target in TRANSITIONS.get(current, set())


def transition(
    row: PageIndex,
    target: IndexState,
    *,
    reason: str | None,
    source: str,
    at: datetime,
) -> IndexEvent | None:
    """Move `row` to `target` if the state machine allows it; returns the event to store."""
    current = row.state
    if current == target and (row.reason or None) == (reason or None):
        return None
    if current != target and not can_move(current, target):
        return None
    row.state = target
    row.reason = reason
    setattr(row, TIMESTAMP_FIELD[target], at)
    row.updated_at = at
    return IndexEvent(
        project_id=row.project_id,
        page_id=row.page_id,
        from_state=current.value,
        to_state=target.value,
        reason=reason,
        source=source,
        occurred_at=at,
    )


_DISCOVER = text(
    """
    WITH fresh AS (
        INSERT INTO index_states (page_id, project_id, state, reason, discovered_at, updated_at)
        SELECT p.id, p.project_id, 'discovered', NULL, :now, :now
          FROM pages p
         WHERE p.project_id = :project
           AND p.status IN ('published', 'held')
           AND NOT EXISTS (SELECT 1 FROM index_states s WHERE s.page_id = p.id)
        ON CONFLICT DO NOTHING
        RETURNING page_id
    )
    INSERT INTO index_events (project_id, page_id, from_state, to_state, reason, source,
                              occurred_at)
    SELECT :project, page_id, NULL, 'discovered', 'Published: in sitemap / linked internally',
           'publish', :now
      FROM fresh
    """
)


async def ensure_discovered(session: AsyncSession, project_id: uuid.UUID, now: datetime) -> int:
    """Every live page gets a state row the moment it is published."""
    result = await session.execute(_DISCOVER, {"project": project_id, "now": now})
    return int(result.rowcount or 0)  # type: ignore[attr-defined]
