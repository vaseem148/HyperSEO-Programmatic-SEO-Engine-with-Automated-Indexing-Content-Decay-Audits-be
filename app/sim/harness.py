"""Detector evaluation on synthetic sites with known ground truth (no database).

Builds a site of N pages in several cohorts, plants decay scenarios of random strength on pages
with measurable traffic, hits whole cohorts with a market slowdown that must *not* be flagged,
simulates 14 months of search data and scores the detector. `scripts/evaluate_detector.py` and
the tests run it over several seeds, so the published precision/recall is not one lucky draw.
"""

import random
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np

from app.decay.detect import PageSeries, QueryRow, detect, evaluate
from app.sim.core import CohortShock, Scenario, SimPage, simulate

HISTORY = 420
AS_OF = date(2026, 11, 15)
KINDS = (
    "ranking_loss",
    "ctr_loss",
    "demand_drop",
    "seasonal_demand",
    "cannibalization",
    "stale_data",
    "recovered",
)


def build_site(seed: int, pages: int = 240) -> tuple[list[SimPage], random.Random]:
    rng = random.Random(seed)
    seasons = ["real_estate", "services", "ac"]
    site = []
    for i in range(pages):
        kind = i % 4
        locale = "en" if (i // 4) % 3 else "ar"
        demand = rng.uniform(40, 220) * (1.0 if locale == "en" else 0.6)
        topic = f"topic {kind} area {i}"
        site.append(
            SimPage(
                key=f"s{seed}-p{i}",
                cohort=f"t{kind}:{locale}",
                locale=locale,
                demand=demand,
                base_position=rng.uniform(3.0, 12.0),
                season=seasons[kind % 3],
                weekend_factor=0.85,
                index_day=AS_OF.toordinal() - HISTORY - rng.randint(0, 60),
                queries=(topic, f"{topic} dubai", f"best {topic}", f"{topic} prices"),
                shares=(0.55, 0.2, 0.15, 0.1),
            )
        )
    return site, rng


def plant(
    site: list[SimPage], rng: random.Random, per_kind: int = 4
) -> tuple[list[Scenario], dict[str, str], dict[str, int]]:
    """Scenarios on pages that get measurable traffic, their labels, and data ages (days)."""
    as_of = AS_OF.toordinal()
    candidates = [p for p in site if p.demand > 80 and p.base_position < 9]
    rng.shuffle(candidates)
    scenarios: list[Scenario] = []
    labels: dict[str, str] = {}
    ages: dict[str, int] = {}
    partners: set[str] = set()
    for kind in KINDS:
        for _ in range(per_kind):
            if len(candidates) < 2:
                break
            page = candidates.pop()
            start = as_of - rng.randint(26, 34)
            partner = None
            refresh: int | None = None
            recovers: bool | None = None
            if kind in ("ranking_loss", "recovered"):
                magnitude = rng.uniform(4.0, 7.0)
            elif kind == "stale_data":
                magnitude, start = rng.uniform(4.5, 6.5), as_of - 125
                ages[page.key] = rng.randint(200, 420)
            elif kind == "cannibalization":
                magnitude = rng.uniform(0.6, 0.8)
                # A sibling captures queries from one page only (the simulator has one spare slot).
                partner = next(
                    c.key
                    for c in site
                    if c.cohort == page.cohort and c.key != page.key and c.key not in partners
                )
                partners.add(partner)
            else:
                magnitude = rng.uniform(0.4, 0.55)
            if kind == "recovered":
                start, refresh, recovers = as_of - 150, as_of - 95, True
            if kind == "seasonal_demand":  # the same dip happened a year earlier
                last_year = start - 364
                scenarios.append(
                    Scenario(page.key, kind, last_year, magnitude, None, last_year + 42, True)
                )
            scenarios.append(Scenario(page.key, kind, start, magnitude, partner, refresh, recovers))
            labels[page.key] = kind
    return scenarios, labels, ages


def run(seed: int, *, pages: int = 240, use_cohort: bool = True) -> dict[str, Any]:
    site, rng = build_site(seed, pages)
    scenarios, labels, ages = plant(site, rng)
    as_of = AS_OF.toordinal()
    start = as_of - HISTORY + 1
    # Market-wide slowdown on two cohorts: not a page problem.
    shocks = [
        CohortShock("t0:en", as_of - 38, 0.68, 10),
        CohortShock("t0:ar", as_of - 38, 0.68, 10),
    ]
    result = simulate(site, scenarios, shocks, start, as_of, seed)
    clicks, impressions, position_sum = result.daily()
    series = [
        PageSeries(
            key=page.key,
            cohort=page.cohort,
            locale=page.locale,
            clicks=clicks[i].astype(np.float64),
            impressions=impressions[i].astype(np.float64),
            position_sum=position_sum[i],
            data_age_days=ages.get(page.key, 20),
        )
        for i, page in enumerate(site)
    ]
    weekly: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0])
    for d in range(len(result.days) - 70, len(result.days)):
        day = date.fromordinal(int(result.days[d]))
        week = (day - timedelta(days=day.weekday())).toordinal()
        for i, page in enumerate(site):
            for s, query in enumerate(result.slot_queries[i]):
                if query:
                    cell = weekly[(page.key, week, query)]
                    cell[0] += int(result.clicks[i, s, d])
                    cell[1] += int(result.impressions[i, s, d])
    queries = [QueryRow(k[0], k[1], k[2], v[0], v[1]) for k, v in weekly.items()]
    found = detect(series, result.days, queries, use_cohort=use_cohort)
    return evaluate(found.findings, labels)


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average over seeds."""
    tp = sum(r["truePositives"] for r in results)
    flagged = sum(r["flagged"] for r in results)
    positives = sum(r["positives"] for r in results)
    kinds: dict[str, dict[str, int]] = defaultdict(
        lambda: {"pages": 0, "detected": 0, "correct": 0}
    )
    for r in results:
        for kind, row in r["perKind"].items():
            kinds[kind]["pages"] += row["pages"]
            kinds[kind]["detected"] += row["detected"]
            kinds[kind]["correct"] += row["diagnosedCorrectly"]
    return {
        "runs": len(results),
        "positives": positives,
        "flagged": flagged,
        "precision": round(tp / flagged, 3) if flagged else 1.0,
        "recall": round(tp / positives, 3) if positives else 1.0,
        "recoveredFlagged": sum(r["recoveredFlagged"] for r in results),
        "perKind": dict(kinds),
    }
