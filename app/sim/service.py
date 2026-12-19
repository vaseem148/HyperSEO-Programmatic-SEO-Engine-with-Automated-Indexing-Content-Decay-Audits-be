"""Glue between the pure simulator and the database: page parameters, index timelines, metric
generation (COPY into Postgres) and the per-project simulation clock."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import numpy as np
import structlog
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.indexing.models import IndexState, PageIndex
from app.modules.indexing.states import TIMESTAMP_FIELD, transition
from app.modules.pages.models import Page, PageStatus
from app.modules.projects.models import Project
from app.modules.projects.service import brand_of
from app.modules.search.models import SimScenario
from app.sim.core import (
    SLOT_OFFSETS,
    SLOTS,
    CohortShock,
    Scenario,
    SimPage,
    ctr_curve,
    index_outcome,
    scalar_uniform,
    season_curve,
    simulate,
    stable_hash,
    visibility,
)

log = structlog.get_logger("sim")

AC_SERVICES = {"ac-maintenance", "ac-repair"}
CHUNK_DAYS = 119  # 17 weeks: chunks start on Mondays, so weekly rows never straddle chunks
DATA_DELAY_DAYS = 2  # metrics exist up to today-2; audits use today-3 (Search Console delay)

Progress = Callable[[int, str], Awaitable[None]]


def project_seed(project: Project) -> int:
    seed = project.sim.get("seed") if project.sim else None
    return int(seed) if seed is not None else stable_hash(project.slug) & 0x7FFFFFFF


def at_day(day: date, key: str, stream: int = 1) -> datetime:
    """A deterministic time of day for simulated events on `day`."""
    minutes = int(scalar_uniform(0, key, stream) * 600)  # 06:00-16:00 UTC
    return datetime.combine(day, time(6, 0), tzinfo=UTC) + timedelta(minutes=minutes)


# ---------------------------------------------------------------------------------------------
# Page parameters


def queries_for(keyword: str, locale: str) -> tuple[str, ...]:
    kw = " ".join(keyword.lower().split())[:120] or "page"
    if locale == "ar":
        return (kw, f"{kw} دبي", f"أفضل {kw}", f"{kw} الأسعار")
    return (kw, f"{kw} dubai", f"best {kw}", f"{kw} prices")


SHARES = (0.55, 0.2, 0.15, 0.1)


def sim_page(
    *,
    page_id: uuid.UUID,
    kind: str,
    locale: str,
    template_id: uuid.UUID | None,
    value_score: float,
    bucket: str,
    keyword: str,
    title: str,
    type_key: str | None,
    indexed_at: datetime | None,
    vertical: str,
    seed: int,
) -> SimPage:
    key = str(page_id)
    u1 = scalar_uniform(seed, key, 21)
    u2 = scalar_uniform(seed, key, 22)
    base = 85.0 if vertical == "real_estate" else 55.0
    demand = base * (0.35 + 1.6 * value_score) * float(np.exp(0.45 * (u1 - 0.5) * 2))
    if locale == "ar":
        demand *= 0.45
    if kind == "hub":
        demand *= 0.6
    elif kind == "home":
        demand *= 1.4
    if bucket == "pass":
        position = 3.5 + 8.0 * u2
    elif bucket == "warn":
        position = 8.0 + 10.0 * u2
    else:
        position = 18.0 + 10.0 * u2
    if vertical == "services":
        season = "ac" if type_key in AC_SERVICES else "services"
        weekend = 1.08
    elif vertical == "real_estate":
        season, weekend = "real_estate", 0.82
    else:
        season, weekend = "flat", 0.9
    cohort = f"{template_id or kind}:{locale}"
    return SimPage(
        key=key,
        cohort=cohort,
        locale=locale,
        demand=demand,
        base_position=position,
        season=season,
        weekend_factor=weekend,
        index_day=indexed_at.date().toordinal() if indexed_at else None,
        queries=queries_for(keyword or title, locale),
        shares=SHARES,
    )


def expected_daily_clicks(page: SimPage, day: date) -> float:
    """Noise-free clicks per day at steady state (used to pick pages with measurable traffic)."""
    doy = np.array([float(day.timetuple().tm_yday)])
    position = page.base_position + SLOT_OFFSETS[: len(page.shares)]
    per_query = np.array(page.shares) * visibility(position) * ctr_curve(position)
    return float(page.demand * season_curve(page.season, doy)[0] * per_query.sum())


async def load_sim_pages(
    session: AsyncSession, project: Project
) -> tuple[list[SimPage], dict[str, uuid.UUID]]:
    vertical = brand_of(project).vertical
    seed = project_seed(project)
    rows = (
        await session.execute(
            select(
                Page.id,
                Page.kind,
                Page.locale,
                Page.template_id,
                Page.value_score,
                Page.bucket,
                Page.keyword,
                Page.title,
                Page.type_key,
                PageIndex.indexed_at,
                PageIndex.state,
            )
            .join(PageIndex, PageIndex.page_id == Page.id)
            .where(Page.project_id == project.id, Page.status == PageStatus.PUBLISHED)
            .order_by(Page.id)
        )
    ).all()
    pages = []
    for r in rows:
        indexed_at = r.indexed_at if r.state == IndexState.INDEXED else None
        pages.append(
            sim_page(
                page_id=r.id,
                kind=r.kind,
                locale=r.locale,
                template_id=r.template_id,
                value_score=r.value_score,
                bucket=r.bucket,
                keyword=r.keyword,
                title=r.title,
                type_key=r.type_key,
                indexed_at=indexed_at,
                vertical=vertical,
                seed=seed,
            )
        )
    return pages, {p.key: uuid.UUID(p.key) for p in pages}


async def load_scenarios(session: AsyncSession, project_id: uuid.UUID) -> list[Scenario]:
    rows = (
        await session.execute(select(SimScenario).where(SimScenario.project_id == project_id))
    ).scalars()
    out = []
    for s in rows:
        params = s.params or {}
        out.append(
            Scenario(
                page_key=str(s.page_id),
                kind=s.kind,
                start_day=s.start_day.toordinal(),
                magnitude=s.magnitude,
                partner_key=str(s.partner_page_id) if s.partner_page_id else None,
                refresh_day=params.get("refreshDay"),
                recovers=params.get("recovers"),
            )
        )
    return out


def cohort_shocks(project: Project) -> list[CohortShock]:
    return [
        CohortShock(
            cohort=s["cohort"],
            start_day=int(s["startDay"]),
            factor=float(s["factor"]),
            ramp_days=int(s.get("rampDays", 14)),
        )
        for s in (project.sim or {}).get("shocks", [])
    ]


# ---------------------------------------------------------------------------------------------
# Metrics


def monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


async def _copy(
    session: AsyncSession, table: str, columns: list[str], records: list[tuple[Any, ...]]
) -> None:
    if not records:
        return
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    driver = raw.driver_connection
    assert driver is not None
    await driver.copy_records_to_table(table, records=records, columns=columns)


async def generate_metrics(session: AsyncSession, project: Project, start: date, end: date) -> int:
    """Simulate [start, end] and store daily page rows plus weekly page x query rows."""
    if end < start:
        return 0
    pages, ids = await load_sim_pages(session, project)
    if not pages:
        return 0
    scenarios = await load_scenarios(session, project.id)
    shocks = cohort_shocks(project)
    seed = project_seed(project)
    total = 0
    await session.execute(
        text(
            "CREATE TEMP TABLE IF NOT EXISTS tmp_query_weekly "
            "(LIKE page_query_weekly INCLUDING DEFAULTS) ON COMMIT DROP"
        )
    )
    chunk_start = start
    while chunk_start <= end:
        # Chunks end on Sundays so weekly sums are complete within a chunk.
        chunk_end = min(end, monday(chunk_start) + timedelta(days=CHUNK_DAYS - 1))
        result = simulate(
            pages, scenarios, shocks, chunk_start.toordinal(), chunk_end.toordinal(), seed
        )
        clicks, impressions, position_sum = result.daily()
        daily: list[tuple[Any, ...]] = []
        day_dates = [date.fromordinal(int(d)) for d in result.days]
        nz_p, nz_d = np.nonzero(impressions)
        for p, d in zip(nz_p.tolist(), nz_d.tolist(), strict=True):
            daily.append(
                (
                    ids[result.page_keys[p]],
                    day_dates[d],
                    project.id,
                    int(clicks[p, d]),
                    int(impressions[p, d]),
                    float(round(position_sum[p, d], 2)),
                    "simulated",
                )
            )
        await _copy(
            session,
            "page_metrics_daily",
            ["page_id", "day", "project_id", "clicks", "impressions", "position_sum", "source"],
            daily,
        )
        total += len(daily)

        weeks = np.array([monday(d).toordinal() for d in day_dates])
        weekly: list[tuple[Any, ...]] = []
        imp = result.impressions.astype(np.int64)
        clk = result.clicks.astype(np.int64)
        pos = imp * result.position.astype(np.float64)
        for week in np.unique(weeks):
            mask = weeks == week
            w_imp = imp[:, :, mask].sum(axis=2)
            w_clk = clk[:, :, mask].sum(axis=2)
            w_pos = pos[:, :, mask].sum(axis=2)
            week_date = date.fromordinal(int(week))
            for p, s in zip(*np.nonzero(w_imp), strict=True):
                query = result.slot_queries[p][s] if s < SLOTS else None
                if not query:
                    continue
                weekly.append(
                    (
                        ids[result.page_keys[p]],
                        week_date,
                        query,
                        project.id,
                        int(w_clk[p, s]),
                        int(w_imp[p, s]),
                        float(round(w_pos[p, s], 2)),
                    )
                )
        await _copy(
            session,
            "tmp_query_weekly",
            [
                "page_id",
                "week_start",
                "query",
                "project_id",
                "clicks",
                "impressions",
                "position_sum",
            ],
            weekly,
        )
        chunk_start = chunk_end + timedelta(days=1)
    await session.execute(
        text(
            """
            INSERT INTO page_query_weekly
                (page_id, week_start, query, project_id, clicks, impressions, position_sum)
            SELECT page_id, week_start, query, project_id, sum(clicks), sum(impressions),
                   sum(position_sum)
              FROM tmp_query_weekly
             GROUP BY page_id, week_start, query, project_id
            ON CONFLICT (page_id, week_start, query) DO UPDATE SET
                clicks = page_query_weekly.clicks + EXCLUDED.clicks,
                impressions = page_query_weekly.impressions + EXCLUDED.impressions,
                position_sum = page_query_weekly.position_sum + EXCLUDED.position_sum
            """
        )
    )
    await session.execute(text("TRUNCATE tmp_query_weekly"))
    return total


# ---------------------------------------------------------------------------------------------
# Index timelines


async def apply_sim_index(session: AsyncSession, project: Project, upto: date) -> int:
    """Advance every live page's index state along its deterministic timeline up to `upto`.

    The timeline is anchored at the page's last submission (or discovery): crawl, then the final
    verdict. Quality matters: held pages carry noindex, deep/orphan pages are often left at
    "Discovered - currently not indexed", warn-bucket pages are indexed less and later.
    """
    seed = project_seed(project)
    rows = (
        await session.execute(
            select(PageIndex, Page.bucket, Page.status, Page.depth, Page.quality)
            .join(Page, Page.id == PageIndex.page_id)
            .where(
                Page.project_id == project.id,
                Page.status.in_([PageStatus.PUBLISHED, PageStatus.HELD]),
            )
            .with_for_update(of=PageIndex)
        )
    ).all()
    upto_ordinal = upto.toordinal()
    changed = 0
    for row, bucket, status, depth, quality in rows:
        anchor_at = row.submitted_at or row.discovered_at
        if anchor_at is None:
            continue
        held = status == PageStatus.HELD
        near_duplicate = any(
            g.get("gate") == "near_duplicate" and g.get("status") != "pass"
            for g in (quality or {}).get("gates", [])
        )
        outcome = index_outcome(
            str(row.page_id),
            bucket=bucket,
            held=held,
            depth=depth,
            near_duplicate=near_duplicate,
            submitted_day=anchor_at.date().toordinal(),
            seed=seed,
        )
        steps: list[tuple[int, IndexState, str | None]] = []
        if outcome.crawl_day is not None and outcome.crawl_day < outcome.final_day:
            steps.append((outcome.crawl_day, IndexState.CRAWLED, None))
        steps.append((outcome.final_day, IndexState(outcome.final_state), outcome.reason))
        for day, state, reason in steps:
            if day > upto_ordinal:
                break
            reached = getattr(row, TIMESTAMP_FIELD[state])
            if reached is not None and reached >= anchor_at and row.state == state:
                continue
            when = max(
                at_day(date.fromordinal(day), f"{row.page_id}:{state.value}"),
                anchor_at + timedelta(hours=1),
            )
            event = transition(row, state, reason=reason, source="simulated", at=when)
            if event is not None:
                session.add(event)
                changed += 1
    return changed
