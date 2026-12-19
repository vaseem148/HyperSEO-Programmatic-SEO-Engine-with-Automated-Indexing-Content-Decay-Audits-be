"""Deterministic search simulator (pure numpy). Labelled "Simulated" everywhere in the UI.

There is no public host and no Search Console property on a laptop, so demo projects run on this
model instead of Google. It is seeded and counter-based: every random number is a hash of
(seed, page, query slot, day, stream), so simulating days 1-100 in one go or in ten chunks gives
identical numbers. That is what lets "Advance 30 days" extend history consistently.

Model, per page p, query slot q and day d:

    impressions ~ demand_p * share_pq * season(d) * weekday(d) * ramp_p(d) * visibility(pos)
                  * cohort shock * scenario effects                  (+ Poisson-like noise)
    position    = base_p + slot offset + post-indexing ramp + scenario shift  (+ noise)
    clicks      ~ impressions * ctr(position) * scenario CTR factor  (+ binomial-like noise)

* Ramp-up: nothing before the page is indexed; impressions build with a 14-day time constant and
  position settles from ~12 places worse over ~25 days.
* Weekly pattern: the UAE weekend is Saturday-Sunday (since 2022).
* Seasonality: a summer dip for real estate; AC services peak in summer and trough in winter.
* Scenarios (ground truth for the decay detector): ranking loss, CTR loss at a stable position,
  demand drop, cannibalization by a sibling page, stale data, and refreshed pages that recover.
"""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
U64 = npt.NDArray[np.uint64]

SLOTS = 5  # 4 own queries + 1 slot for queries captured from a cannibalised sibling
SLOT_OFFSETS = np.array([0.0, 1.2, -0.6, 2.2, 0.5])
SCENARIO_KINDS = (
    "ranking_loss",
    "ctr_loss",
    "demand_drop",
    "seasonal_demand",
    "cannibalization",
    "stale_data",
    "recovered",
)
REFRESH_SUCCESS = {
    "ranking_loss": 0.75,
    "stale_data": 0.85,
    "ctr_loss": 0.8,
    "cannibalization": 0.65,
    "demand_drop": 0.1,
    "seasonal_demand": 0.0,
    "recovered": 1.0,
}

_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)
_C3 = np.uint64(0x94D049BB133111EB)


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def _splitmix(x: U64) -> U64:
    with np.errstate(over="ignore"):
        x = x + _C1
        x = (x ^ (x >> np.uint64(30))) * _C2
        x = (x ^ (x >> np.uint64(27))) * _C3
        return x ^ (x >> np.uint64(31))


def uniform(seed: int, page: U64, slot: U64, day: U64, stream: int) -> F64:
    """Counter-based uniform numbers in (0, 1); arguments broadcast."""
    with np.errstate(over="ignore"):
        key = (
            np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
            ^ (page * np.uint64(0xD6E8FEB86659FD93))
            ^ (slot * np.uint64(0xA0761D6478BD642F))
            ^ (day * np.uint64(0xE7037ED1A0B428DB))
            ^ np.uint64(stream * 0x8EBC6AF09C88C6E3 & 0xFFFFFFFFFFFFFFFF)
        )
    bits = _splitmix(_splitmix(key))
    return ((bits >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def normal(seed: int, page: U64, slot: U64, day: U64, stream: int) -> F64:
    u1 = uniform(seed, page, slot, day, stream)
    u2 = uniform(seed, page, slot, day, stream + 1000)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def scalar_uniform(seed: int, key: str, stream: int) -> float:
    page = np.array([stable_hash(key)], dtype=np.uint64)
    zero = np.zeros(1, dtype=np.uint64)
    return float(uniform(seed, page, zero, zero, stream)[0])


def ctr_curve(position: F64) -> F64:
    """Expected organic CTR by average position (pos 1 ~32%, 3 ~11%, 10 ~2.8%, 20 ~1.2%)."""
    pos = np.maximum(position, 1.0)
    return 0.32 / (1.0 + 0.85 * (pos - 1.0) ** 1.15)


def visibility(position: F64) -> F64:
    """Share of searches where the page is shown at all: falls off beyond page one."""
    return 1.0 / (1.0 + np.exp((position - 14.0) / 2.5))


def _circular_gauss(doy: F64, center: float, width: float) -> F64:
    dist = np.abs(doy - center)
    dist = np.minimum(dist, 365.0 - dist)
    return np.exp(-((dist / width) ** 2))


def season_curve(profile: str, doy: F64) -> F64:
    if profile == "real_estate":
        return 1.0 - 0.22 * _circular_gauss(doy, 215, 40) + 0.08 * _circular_gauss(doy, 20, 50)
    if profile == "services":
        return 1.0 - 0.12 * _circular_gauss(doy, 215, 45)
    if profile == "ac":
        return 0.5 + 1.15 * _circular_gauss(doy, 205, 60)
    return np.ones_like(doy)


def smoothstep(x: F64) -> F64:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class SimPage:
    key: str
    cohort: str
    locale: str
    demand: float  # impressions/day at full visibility, before season and weekday effects
    base_position: float
    season: str
    weekend_factor: float
    index_day: int | None  # date ordinal when indexed; None: never indexed (no traffic)
    queries: tuple[str, ...]
    shares: tuple[float, ...]


@dataclass(frozen=True)
class Scenario:
    page_key: str
    kind: str
    start_day: int
    magnitude: float
    partner_key: str | None = None
    refresh_day: int | None = None
    recovers: bool | None = None  # None: decided deterministically from the kind's success rate


@dataclass(frozen=True)
class CohortShock:
    cohort: str
    start_day: int
    factor: float  # demand multiplier once fully applied
    ramp_days: int = 14


@dataclass
class SimResult:
    days: I64  # date ordinals
    page_keys: list[str]
    impressions: npt.NDArray[np.int32]  # (P, SLOTS, D)
    clicks: npt.NDArray[np.int32]
    position: npt.NDArray[np.float32]
    slot_queries: list[list[str | None]] = field(default_factory=list)

    def daily(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], F64]:
        """Page-level daily totals: clicks, impressions and impression-weighted position sums."""
        imp = self.impressions.astype(np.int64)
        return (
            self.clicks.sum(axis=1, dtype=np.int64),
            imp.sum(axis=1),
            (imp * self.position).sum(axis=1, dtype=np.float64),
        )


def recovery_factor(scenario: Scenario, days: I64, seed: int) -> F64:
    """1 while a scenario is active; fades to 0 after a successful refresh."""
    if scenario.refresh_day is None:
        return np.ones(days.shape)
    recovers = scenario.recovers
    if recovers is None:
        chance = REFRESH_SUCCESS.get(scenario.kind, 0.5)
        recovers = scalar_uniform(seed, scenario.page_key + ":refresh", 7) < chance
    if not recovers:
        return np.ones(days.shape)
    lag = 7
    return 1.0 - smoothstep((days - scenario.refresh_day - lag) / 21.0)


def simulate(
    pages: Sequence[SimPage],
    scenarios: Sequence[Scenario],
    shocks: Sequence[CohortShock],
    start_day: int,
    end_day: int,
    seed: int,
) -> SimResult:
    days = np.arange(start_day, end_day + 1, dtype=np.int64)
    n_days = len(days)
    n_pages = len(pages)
    if n_days <= 0 or n_pages == 0:
        empty_i = np.zeros((n_pages, SLOTS, max(n_days, 0)), dtype=np.int32)
        return SimResult(
            days,
            [p.key for p in pages],
            empty_i,
            empty_i.copy(),
            np.zeros(empty_i.shape, dtype=np.float32),
        )
    doy = np.array([date.fromordinal(int(d)).timetuple().tm_yday for d in days], dtype=np.float64)
    weekday = (days - 1) % 7  # date.fromordinal(1) is a Monday -> 0; Saturday 5, Sunday 6
    weekend = (weekday == 5) | (weekday == 6)
    friday = weekday == 4

    index = {p.key: i for i, p in enumerate(pages)}
    page_hash = np.array([stable_hash(p.key) for p in pages], dtype=np.uint64)
    demand = np.array([p.demand for p in pages])
    base_pos = np.array([p.base_position for p in pages])
    shares = np.zeros((n_pages, SLOTS))
    queries: list[list[str | None]] = []
    for i, page in enumerate(pages):
        own = list(page.queries[: SLOTS - 1])
        shares[i, : len(own)] = page.shares[: len(own)]
        queries.append([*own, *([None] * (SLOTS - len(own)))])

    season = np.vstack([season_curve(p.season, doy) for p in pages])
    week = np.where(weekend[None, :], np.array([p.weekend_factor for p in pages])[:, None], 1.0)
    week = np.where(friday[None, :], week * 0.96, week)

    ramp = np.zeros((n_pages, n_days))
    ramp_shift = np.zeros((n_pages, n_days))
    for i, page in enumerate(pages):
        if page.index_day is None:
            continue
        since = (days - page.index_day).astype(np.float64)
        live = since >= 0
        ramp[i] = np.where(live, 1.0 - np.exp(-np.maximum(since, 0) / 14.0), 0.0)
        ramp_shift[i] = np.where(live, 12.0 * np.exp(-np.maximum(since, 0) / 25.0), 0.0)

    shock = np.ones((n_pages, n_days))
    for cohort_shock in shocks:
        rows = [i for i, p in enumerate(pages) if p.cohort == cohort_shock.cohort]
        if rows:
            progress = smoothstep((days - cohort_shock.start_day) / max(cohort_shock.ramp_days, 1))
            shock[rows] *= 1.0 - (1.0 - cohort_shock.factor) * progress

    pos_shift = np.zeros((n_pages, n_days))
    ctr_mult = np.ones((n_pages, n_days))
    demand_mult = np.ones((n_pages, n_days))
    slot_mult = np.ones((n_pages, SLOTS, n_days))
    transfers: list[tuple[int, int, F64]] = []  # (victim, partner, lost share of slot 0)
    for scenario in scenarios:
        v = index.get(scenario.page_key)
        if v is None:
            continue
        fade = recovery_factor(scenario, days, seed)
        onset = smoothstep((days - scenario.start_day) / 10.0) * fade
        m = scenario.magnitude
        if scenario.kind in ("ranking_loss", "recovered"):
            pos_shift[v] += m * onset
        elif scenario.kind == "ctr_loss":
            ctr_mult[v] *= 1.0 - m * onset
        elif scenario.kind in ("demand_drop", "seasonal_demand"):
            demand_mult[v] *= 1.0 - m * onset
        elif scenario.kind == "stale_data":
            gradual = np.clip((days - scenario.start_day) / 120.0, 0.0, 1.0) * fade
            pos_shift[v] += m * gradual
            ctr_mult[v] *= 1.0 - 0.15 * gradual
        elif scenario.kind == "cannibalization" and scenario.partner_key in index:
            j = index[scenario.partner_key]
            lost = m * onset
            slot_mult[v, 0] *= 1.0 - lost
            transfers.append((v, j, lost))
            queries[j][SLOTS - 1] = queries[v][0]

    slot_idx = np.arange(SLOTS, dtype=np.uint64)[None, :, None]
    day_u = days.astype(np.uint64)[None, None, :]
    page_u = page_hash[:, None, None]

    expected_pos = (
        base_pos[:, None, None]
        + SLOT_OFFSETS[None, :, None]
        + ramp_shift[:, None, :]
        + pos_shift[:, None, :]
    )
    lam_page = demand[:, None] * season * week * ramp * shock * demand_mult
    lam = lam_page[:, None, :] * shares[:, :, None] * slot_mult * visibility(expected_pos)
    for victim, partner, lost in transfers:
        captured = (
            lam_page[victim] * shares[victim, 0] * lost * 0.9 * visibility(expected_pos[victim, 0])
        )
        lam[partner, SLOTS - 1] += captured
        expected_pos[partner, SLOTS - 1] = expected_pos[victim, 0] - 0.5

    z_imp = normal(seed, page_u, slot_idx, day_u, 1)
    z_pos = normal(seed, page_u, slot_idx, day_u, 2)
    z_ctr = normal(seed, page_u, slot_idx, day_u, 3)
    z_clk = normal(seed, page_u, slot_idx, day_u, 4)

    impressions = np.maximum(0.0, np.rint(lam + np.sqrt(lam) * z_imp))
    position = np.maximum(1.0, expected_pos + 0.6 * z_pos)
    ctr = np.clip(ctr_curve(position) * ctr_mult[:, None, :] * np.exp(0.08 * z_ctr), 0.0, 0.95)
    mean_clicks = impressions * ctr
    clicks = np.clip(
        np.rint(mean_clicks + np.sqrt(mean_clicks * (1.0 - ctr)) * z_clk), 0.0, impressions
    )
    return SimResult(
        days=days,
        page_keys=[p.key for p in pages],
        impressions=impressions.astype(np.int32),
        clicks=clicks.astype(np.int32),
        position=np.round(position, 2).astype(np.float32),
        slot_queries=queries,
    )


# ---------------------------------------------------------------------------------------------
# Indexing simulation


@dataclass(frozen=True)
class IndexOutcome:
    crawl_day: int | None
    final_state: str  # indexed | excluded
    final_day: int
    reason: str


def index_outcome(
    page_key: str,
    *,
    bucket: str,
    held: bool,
    depth: int | None,
    near_duplicate: bool,
    submitted_day: int,
    seed: int,
) -> IndexOutcome:
    """When (and whether) a submitted page gets crawled and indexed. Quality-aware:
    thin/warn pages are crawled later and indexed less often; held pages carry `noindex`."""
    u1 = scalar_uniform(seed, page_key, 11)
    u2 = scalar_uniform(seed, page_key, 12)
    u3 = scalar_uniform(seed, page_key, 13)
    if held:
        crawl = submitted_day + 2 + math.floor(u1 * 10)
        return IndexOutcome(crawl, "excluded", crawl, "Excluded by 'noindex' tag")
    if (depth is None or depth > 3) and u2 < 0.5:
        return IndexOutcome(
            None, "excluded", submitted_day + 21, "Discovered - currently not indexed"
        )
    if bucket == "pass":
        crawl = submitted_day + 1 + math.floor(u1 * 5)
        if u2 < 0.95:
            return IndexOutcome(
                crawl, "indexed", crawl + math.floor(u3 * 6), "Submitted and indexed"
            )
        return IndexOutcome(crawl, "excluded", crawl + 3, "Crawled - currently not indexed")
    crawl = submitted_day + 3 + math.floor(u1 * 16)
    if u2 < 0.55:
        return IndexOutcome(
            crawl, "indexed", crawl + 3 + math.floor(u3 * 22), "Submitted and indexed"
        )
    reason = (
        "Duplicate without user-selected canonical"
        if near_duplicate
        else "Crawled - currently not indexed"
    )
    return IndexOutcome(crawl, "excluded", crawl + 5, reason)


def inspection_verdict(state: str, reason: str | None) -> tuple[str, str]:
    """Map a simulated index state to URL Inspection API fields (verdict, coverageState)."""
    if state == "indexed":
        return "PASS", "Submitted and indexed"
    if state == "excluded":
        return "NEUTRAL", reason or "Crawled - currently not indexed"
    if state == "crawled":
        return "NEUTRAL", "Crawled - currently not indexed"
    return "NEUTRAL", "Discovered - currently not indexed"
