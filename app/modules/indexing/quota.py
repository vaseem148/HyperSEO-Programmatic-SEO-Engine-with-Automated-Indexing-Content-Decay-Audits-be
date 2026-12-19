"""Atomic quota ledger for rate-limited Google APIs (URL Inspection: 2,000/day, 600/minute per
property).

Every consumer takes units with one conditional UPDATE:

    UPDATE quota_ledger SET remaining = remaining - :n
     WHERE project_id = :p AND api = :api AND window = :w AND window_start = :s
       AND remaining >= :n
    RETURNING remaining

Postgres row locks serialise concurrent updates and re-check the WHERE clause after the lock is
granted, so 50 concurrent requests against 30 remaining units yield exactly 30 grants: no
read-then-write race, no counter going negative. The day and minute windows are taken in a fixed
order inside one savepoint, so a grant is all-or-nothing and the order cannot deadlock.

The daily quota resets at midnight Pacific time; we use a fixed UTC-8 offset (ignoring daylight
saving), which errs on the safe side by at most an hour.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.indexing.models import QuotaWindow

INSPECTION_API = "url_inspection"
PACIFIC_OFFSET = timedelta(hours=-8)


def day_window(now: datetime) -> datetime:
    local = now.astimezone(UTC) + PACIFIC_OFFSET
    start_local = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return start_local - PACIFIC_OFFSET


def minute_window(now: datetime) -> datetime:
    return now.astimezone(UTC).replace(second=0, microsecond=0)


@dataclass(frozen=True)
class QuotaLimits:
    per_day: int
    per_minute: int


async def _ensure(
    session: AsyncSession,
    project_id: uuid.UUID,
    api: str,
    window: str,
    start: datetime,
    limit: int,
) -> None:
    await session.execute(
        insert(QuotaWindow)
        .values(
            project_id=project_id,
            api=api,
            window=window,
            window_start=start,
            limit=limit,
            remaining=limit,
        )
        .on_conflict_do_nothing()
    )


_TAKE = text(
    "UPDATE quota_ledger SET remaining = remaining - :n "
    'WHERE project_id = :p AND api = :api AND "window" = :w AND window_start = :s '
    "AND remaining >= :n RETURNING remaining"
)


async def acquire(
    session: AsyncSession,
    project_id: uuid.UUID,
    api: str,
    n: int,
    now: datetime,
    limits: QuotaLimits,
) -> bool:
    """Take `n` units from both windows, or nothing. Runs in the caller's transaction."""
    day, minute = day_window(now), minute_window(now)
    await _ensure(session, project_id, api, "day", day, limits.per_day)
    await _ensure(session, project_id, api, "minute", minute, limits.per_minute)
    savepoint = await session.begin_nested()
    params = {"p": project_id, "api": api, "n": n}
    got_day = (await session.execute(_TAKE, {**params, "w": "day", "s": day})).first()
    got_minute = (
        (await session.execute(_TAKE, {**params, "w": "minute", "s": minute})).first()
        if got_day
        else None
    )
    if got_day and got_minute:
        await savepoint.commit()
        return True
    await savepoint.rollback()
    return False


async def set_remaining(
    session: AsyncSession,
    project_id: uuid.UUID,
    api: str,
    remaining: int,
    now: datetime,
    limits: QuotaLimits,
) -> None:
    """Demo control (simulated projects only): pretend part of today's quota is used up."""
    day = day_window(now)
    await _ensure(session, project_id, api, "day", day, limits.per_day)
    await session.execute(
        text(
            "UPDATE quota_ledger SET remaining = :r WHERE project_id = :p AND api = :api "
            "AND \"window\" = 'day' AND window_start = :s"
        ),
        {"r": max(0, min(remaining, limits.per_day)), "p": project_id, "api": api, "s": day},
    )


async def status(
    session: AsyncSession, project_id: uuid.UUID, api: str, now: datetime, limits: QuotaLimits
) -> dict[str, object]:
    day, minute = day_window(now), minute_window(now)
    rows = (
        await session.execute(
            text(
                'SELECT "window", remaining FROM quota_ledger WHERE project_id = :p '
                "AND api = :api AND ((\"window\" = 'day' AND window_start = :d) "
                "OR (\"window\" = 'minute' AND window_start = :m))"
            ),
            {"p": project_id, "api": api, "d": day, "m": minute},
        )
    ).all()
    remaining = {r[0]: int(r[1]) for r in rows}
    return {
        "api": api,
        "dayLimit": limits.per_day,
        "dayRemaining": remaining.get("day", limits.per_day),
        "minuteLimit": limits.per_minute,
        "minuteRemaining": remaining.get("minute", limits.per_minute),
        "resetsAt": (day + timedelta(days=1)).isoformat(),
    }
