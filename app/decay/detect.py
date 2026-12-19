"""Content-decay detection and diagnosis (pure numpy; the audit service feeds it from Postgres).

For every page with enough traffic, with data up to `as_of` (today - 3, Search Console delay):

1. Windows: last 28 days (L), the 28 days before (P), the best 28-day window of the past year
   before L (peak), and the same windows a year earlier (seasonality check).
2. Cohort control: pages of the same template and locale share demand shocks (market slowdowns,
   seasons). We divide by the cohort median ratio, so a page is only flagged when it does worse
   than its siblings:  adj_ratio = (L / P) / median_cohort(L / P).
3. Trend: Mann-Kendall test and Theil-Sen slope on cohort-adjusted weekly clicks (16 weeks), and
   a single changepoint (best SSE split of log1p daily clicks, last 180 days).
4. Flag when adj_ratio <= 0.75, or when the page is <= 65% of its cohort-adjusted peak with a
   significant downward trend (slow decay). Either way the drop must exceed Poisson noise
   (2.6 sigma, 3.5 against the peak) and cost at least ~10 clicks/month.
5. Diagnose (first rule that fires): cannibalization (a sibling picked up >= 40% of the lost
   impressions on the page's top queries) -> stale data (data >= 180 days old and position worse
   by >= 1) -> ranking loss (position worse by >= 2) -> CTR loss (impressions held, CTR down by
   >= 25%) -> query loss (one query explains >= 70% of the loss, the others held) -> demand drop.
   A drop that matches last year's same-season drop is marked seasonal and de-prioritised.
6. Lost clicks/month = expected (P x cohort ratio) - L, scaled to 30 days. Confidence blends the
   Mann-Kendall p-value, changepoint strength and volume; priority = lost x confidence
   (x 0.3 if seasonal).
"""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from app.decay.stats import mann_kendall, rolling_sum, single_changepoint, theil_sen

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

WINDOW = 28
MIN_PREV_CLICKS = 40
FLAG_RATIO = 0.75
PEAK_RATIO = 0.65
MIN_LOST = 10.0
Z_RATIO = 2.6
Z_PEAK = 3.5
DIAGNOSES = (
    "cannibalization",
    "stale_data",
    "ranking_loss",
    "ctr_loss",
    "query_loss",
    "demand_drop",
    "seasonal_demand",
)


@dataclass
class PageSeries:
    key: str
    cohort: str
    locale: str
    clicks: F64  # daily, aligned with `days`; the last element is `as_of`
    impressions: F64
    position_sum: F64
    data_age_days: int | None = None


@dataclass(frozen=True)
class QueryRow:
    page_key: str
    week: int  # ordinal of the week's Monday
    query: str
    clicks: int
    impressions: int


@dataclass
class Finding:
    key: str
    diagnosis: str
    seasonal: bool
    confidence: float
    lost_clicks_month: float
    priority: float
    changepoint_day: int | None
    signals: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionResult:
    findings: list[Finding]
    scanned: int
    eligible: int
    cohort_ratios: dict[str, float]


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else 1.0


def _position(position_sum: F64, impressions: F64) -> float | None:
    imp = float(impressions.sum())
    return float(position_sum.sum()) / imp if imp > 0 else None


def _weekly(values: F64, weeks: int) -> F64:
    """Sum the last `weeks` complete 7-day blocks ending at the last element."""
    n = weeks * 7
    tail = values[-n:] if len(values) >= n else np.concatenate([np.zeros(n - len(values)), values])
    return tail.reshape(weeks, 7).sum(axis=1)


def _median(values: Sequence[Any], default: float = 1.0) -> float:
    return float(np.median(values)) if values else default


def cohort_factors(
    pages: Sequence[PageSeries], use_cohort: bool
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, F64], dict[str, float]]:
    """Median ratios per cohort (clicks L/P, impressions L/P, L/peak) and a weekly index."""
    by_cohort: dict[str, list[PageSeries]] = defaultdict(list)
    for page in pages:
        by_cohort[page.cohort].append(page)
    click_ratio: dict[str, float] = {}
    imp_ratio: dict[str, float] = {}
    peak_ratio: dict[str, float] = {}
    weekly_index: dict[str, F64] = {}
    last_year: dict[str, float] = {}
    for cohort, members in by_cohort.items():
        if not use_cohort:
            click_ratio[cohort] = imp_ratio[cohort] = peak_ratio[cohort] = 1.0
            last_year[cohort] = 1.0
            weekly_index[cohort] = np.ones(16)
            continue
        c_r, i_r, p_r, w_rows, y_r = [], [], [], [], []
        for page in members:
            ly = _last_year(page.clicks)
            if ly is not None and ly[1] >= 20:
                y_r.append(ly[0] / ly[1])
            last, prev = page.clicks[-WINDOW:].sum(), page.clicks[-2 * WINDOW : -WINDOW].sum()
            if prev >= 20:
                c_r.append(last / prev)
                imp_last = page.impressions[-WINDOW:].sum()
                imp_prev = page.impressions[-2 * WINDOW : -WINDOW].sum()
                if imp_prev > 0:
                    i_r.append(imp_last / imp_prev)
            history = page.clicks[-365:-WINDOW]
            if len(history) >= WINDOW:
                peak = float(rolling_sum(history, WINDOW).max())
                if peak >= 20:
                    p_r.append(last / peak)
            weeks = _weekly(page.clicks, 16)
            if weeks.mean() >= 5:
                w_rows.append(weeks / weeks.mean())
        enough = len(c_r) >= 3
        click_ratio[cohort] = _median(c_r) if enough else 1.0
        imp_ratio[cohort] = _median(i_r) if len(i_r) >= 3 else 1.0
        peak_ratio[cohort] = _median(p_r) if len(p_r) >= 3 else 1.0
        last_year[cohort] = _median(y_r) if len(y_r) >= 3 else 1.0
        weekly_index[cohort] = (
            np.maximum(np.median(np.vstack(w_rows), axis=0), 0.05)
            if len(w_rows) >= 3
            else np.ones(16)
        )
    return click_ratio, imp_ratio, peak_ratio, weekly_index, last_year


def _last_year(clicks: F64) -> tuple[float, float] | None:
    """(same 28 days last year, the 28 days before that) or None without a year of data."""
    if len(clicks) < 364 + 2 * WINDOW:
        return None
    return (
        float(clicks[-364 - WINDOW : -364].sum()),
        float(clicks[-364 - 2 * WINDOW : -364 - WINDOW].sum()),
    )


def cannibalization_partner(
    key: str, locale_of: dict[str, str], queries: Sequence[QueryRow], last_week: int
) -> tuple[str | None, float, list[dict[str, Any]]]:
    """Did a sibling page pick up the impressions this page lost on its top queries?"""
    after_weeks = {last_week - 7 * i for i in range(4)}
    before_weeks = {last_week - 7 * i for i in range(4, 8)}
    own_before: dict[str, float] = defaultdict(float)
    own_after: dict[str, float] = defaultdict(float)
    for row in queries:
        if row.page_key != key:
            continue
        if row.week in before_weeks:
            own_before[row.query] += row.impressions / 4
        elif row.week in after_weeks:
            own_after[row.query] += row.impressions / 4
    top = sorted(own_before, key=lambda q: -own_before[q])[:3]
    lost = {q: own_before[q] - own_after.get(q, 0.0) for q in top}
    total_lost = sum(v for v in lost.values() if v > 0)
    details = [
        {"query": q, "before": round(own_before[q], 1), "after": round(own_after.get(q, 0.0), 1)}
        for q in top
    ]
    if total_lost <= 0:
        return None, 0.0, details
    gains: dict[str, float] = defaultdict(float)
    locale = locale_of.get(key)
    for row in queries:
        if row.page_key == key or row.query not in lost or locale_of.get(row.page_key) != locale:
            continue
        if row.week in after_weeks:
            gains[row.page_key] += row.impressions / 4
        elif row.week in before_weeks:
            gains[row.page_key] -= row.impressions / 4
    if not gains:
        return None, 0.0, details
    partner = max(gains, key=lambda k: gains[k])
    share = gains[partner] / total_lost
    return (partner if share > 0 else None), max(0.0, share), details


def query_concentration(
    key: str, queries: Sequence[QueryRow], last_week: int
) -> tuple[str | None, float]:
    after_weeks = {last_week - 7 * i for i in range(4)}
    before_weeks = {last_week - 7 * i for i in range(4, 8)}
    before: dict[str, float] = defaultdict(float)
    after: dict[str, float] = defaultdict(float)
    for row in queries:
        if row.page_key != key:
            continue
        if row.week in before_weeks:
            before[row.query] += row.impressions
        elif row.week in after_weeks:
            after[row.query] += row.impressions
    losses = {q: before[q] - after.get(q, 0.0) for q in before if before[q] > after.get(q, 0.0)}
    total = sum(losses.values())
    if total <= 0:
        return None, 0.0
    query = max(losses, key=lambda q: losses[q])
    rest_before = sum(v for q, v in before.items() if q != query)
    rest_after = sum(v for q, v in after.items() if q != query)
    if rest_before > 0 and rest_after / rest_before < 0.85:
        return query, 0.0  # the other queries fell too: not a single-query loss
    return query, losses[query] / total


def detect(
    pages: Sequence[PageSeries],
    days: I64,
    queries: Sequence[QueryRow] = (),
    *,
    use_cohort: bool = True,
    min_prev_clicks: float = MIN_PREV_CLICKS,
) -> DetectionResult:
    if len(days) < 2 * WINDOW:
        return DetectionResult([], len(pages), 0, {})
    click_r, imp_r, peak_r, weekly_index, ly_r = cohort_factors(pages, use_cohort)
    locale_of = {p.key: p.locale for p in pages}
    as_of = int(days[-1])
    last_week = as_of - ((as_of - 1) % 7) - 7  # Monday of the last complete week
    findings: list[Finding] = []
    eligible = 0
    for page in pages:
        clicks, imps, pos = page.clicks, page.impressions, page.position_sum
        last = float(clicks[-WINDOW:].sum())
        prev = float(clicks[-2 * WINDOW : -WINDOW].sum())
        history = clicks[-365:-WINDOW]
        rolled = rolling_sum(history, WINDOW) if len(history) >= WINDOW else np.zeros(1)
        peak = float(rolled.max())
        peak_end = int(np.argmax(rolled)) + WINDOW if len(history) >= WINDOW else 0
        if prev < min_prev_clicks and peak < min_prev_clicks * 1.5:
            continue
        eligible += 1
        r_c, r_i, r_p = click_r[page.cohort], imp_r[page.cohort], peak_r[page.cohort]
        adj_ratio = _ratio(last, prev * r_c) if prev >= min_prev_clicks else 1.0
        adj_peak = _ratio(last / peak, r_p) if peak > 0 else 1.0

        weeks = _weekly(clicks, 16) / weekly_index[page.cohort]
        mk = mann_kendall(weeks)
        slope = theil_sen(weeks)
        tail = np.log1p(clicks[-180:])
        cp = single_changepoint(tail, 14)
        cp_day = int(days[-len(tail) + cp.index]) if cp.index is not None else None

        by_ratio = adj_ratio <= FLAG_RATIO
        # Slow or older decay: far below the cohort-adjusted peak, with a significant downward
        # trend or a clear level shift down.
        shifted_down = cp.gain >= 0.3 and cp.mean_after < cp.mean_before
        by_peak = adj_peak <= PEAK_RATIO and ((mk.p_decreasing < 0.05 and mk.s < 0) or shifted_down)
        if not (by_ratio or by_peak):
            continue
        expected_recent = prev * r_c if by_ratio else peak * r_p
        # Click counts are noisy: require the drop to stand out from Poisson noise of both
        # windows. Hundreds of pages are tested at once, so the bar is ~2.6 sigma, and higher
        # against the peak (a maximum is biased upwards).
        scale = r_c if by_ratio else r_p
        noise = math.sqrt(max(expected_recent * scale + last, 1.0))
        z_drop = (expected_recent - last) / noise
        if z_drop < (Z_RATIO if by_ratio else Z_PEAK):
            continue
        lost = max(0.0, expected_recent - last) * 30.0 / WINDOW
        if lost < MIN_LOST:
            continue

        # Diagnosis signals against the baseline window (previous 28 days, or the peak window
        # for slow decay).
        if by_ratio:
            base = slice(-2 * WINDOW, -WINDOW)
            base_imps, base_pos, base_clicks = imps[base], pos[base], clicks[base]
        else:
            start = len(clicks) - 365 + peak_end - WINDOW
            start = max(0, start)
            base_imps = imps[start : start + WINDOW]
            base_pos = pos[start : start + WINDOW]
            base_clicks = clicks[start : start + WINDOW]
        pos_last = _position(pos[-WINDOW:], imps[-WINDOW:])
        pos_base = _position(base_pos, base_imps)
        pos_delta = (pos_last - pos_base) if pos_last is not None and pos_base is not None else 0.0
        imp_last, imp_base = float(imps[-WINDOW:].sum()), float(base_imps.sum())
        imp_ratio = _ratio(imp_last, imp_base * (r_i if by_ratio else 1.0))
        ctr_last = _ratio(last, imp_last) if imp_last else 0.0
        ctr_base = _ratio(float(base_clicks.sum()), imp_base) if imp_base else 0.0
        ctr_ratio = _ratio(ctr_last, ctr_base) if ctr_base else 1.0

        partner, partner_share, top_queries = cannibalization_partner(
            page.key, locale_of, queries, last_week
        )
        top_query, concentration = query_concentration(page.key, queries, last_week)

        # Seasonality: did the same weeks drop by a similar amount last year?
        # (both years cohort-adjusted, so a market-wide slowdown does not hide the pattern)
        seasonal = False
        yoy: float | None = None
        ly = _last_year(clicks)
        if by_ratio and ly is not None and ly[1] >= 20:
            ly_drop = (ly[0] / ly[1]) / ly_r[page.cohort]
            yoy = _ratio(last, ly[0]) if ly[0] else None
            seasonal = ly_drop <= 0.85 and adj_ratio / ly_drop >= 0.8

        if partner is not None and partner_share >= 0.4:
            diagnosis = "cannibalization"
        elif (page.data_age_days or 0) >= 180 and pos_delta >= 1.0:
            diagnosis = "stale_data"
        elif pos_delta >= 2.0:
            diagnosis = "ranking_loss"
        elif imp_ratio >= 0.85 and ctr_ratio <= 0.75:
            diagnosis = "ctr_loss"
        elif top_query is not None and concentration >= 0.7:
            diagnosis = "query_loss"
        else:
            diagnosis = "demand_drop"
        if seasonal and diagnosis in ("demand_drop", "query_loss"):
            diagnosis = "seasonal_demand"

        p_mk = mk.p_decreasing if mk.s < 0 else 1.0
        confidence = (
            0.5 * (1.0 - p_mk)
            + 0.3 * min(1.0, cp.gain / 0.5)
            + 0.2 * min(1.0, max(prev, peak) / 150.0)
        )
        confidence = round(max(0.05, min(0.99, confidence)), 3)
        priority = lost * confidence * (0.3 if diagnosis == "seasonal_demand" else 1.0)
        findings.append(
            Finding(
                key=page.key,
                diagnosis=diagnosis,
                seasonal=seasonal,
                confidence=confidence,
                lost_clicks_month=round(lost, 1),
                priority=round(priority, 2),
                changepoint_day=cp_day if cp.gain >= 0.15 else None,
                signals={
                    "trigger": "ratio" if by_ratio else "peak",
                    "last28": last,
                    "prev28": prev,
                    "peak28": peak,
                    "cohortRatio": round(r_c, 3),
                    "adjRatio": round(adj_ratio, 3),
                    "adjPeakRatio": round(adj_peak, 3),
                    "zDrop": round(z_drop, 2),
                    "mkS": mk.s,
                    "mkP": round(p_mk, 4),
                    "theilSenPerWeek": round(slope, 2),
                    "changepointGain": round(cp.gain, 3),
                    "positionDelta": round(pos_delta, 2),
                    "positionLast": round(pos_last, 2) if pos_last else None,
                    "impressionRatio": round(imp_ratio, 3),
                    "ctrRatio": round(ctr_ratio, 3),
                    "dataAgeDays": page.data_age_days,
                    "yoy": round(yoy, 3) if yoy is not None else None,
                    "seasonal": seasonal,
                },
                evidence={
                    "partnerKey": partner,
                    "partnerShare": round(partner_share, 3),
                    "topQueries": top_queries,
                    "topLostQuery": top_query,
                    "queryConcentration": round(concentration, 3),
                },
            )
        )
    findings.sort(key=lambda f: -f.priority)
    return DetectionResult(findings, len(pages), eligible, click_r)


# ---------------------------------------------------------------------------------------------
# Evaluation against simulator ground truth

EXPECTED = {
    "ranking_loss": {"ranking_loss"},
    "ctr_loss": {"ctr_loss"},
    "demand_drop": {"demand_drop", "query_loss"},
    "seasonal_demand": {"seasonal_demand"},
    "cannibalization": {"cannibalization"},
    "stale_data": {"stale_data"},
}


def evaluate(findings: Sequence[Finding], labels: dict[str, str]) -> dict[str, Any]:
    """Precision/recall of detection, and diagnosis accuracy, per scenario kind.

    `labels` maps page key -> scenario kind for pages with an active (unrefreshed) scenario;
    "recovered" pages and all unlabelled pages are negatives.
    """
    flagged = {f.key: f for f in findings}
    positives = {k for k, kind in labels.items() if kind in EXPECTED}
    tp = positives & set(flagged)
    precision = len(tp) / len(flagged) if flagged else 1.0
    recall = len(tp) / len(positives) if positives else 1.0
    per_kind: dict[str, dict[str, Any]] = {}
    for kind, expected in EXPECTED.items():
        keys = [k for k, v in labels.items() if v == kind]
        if not keys:
            continue
        detected = [k for k in keys if k in flagged]
        correct = [k for k in detected if flagged[k].diagnosis in expected]
        per_kind[kind] = {
            "pages": len(keys),
            "detected": len(detected),
            "recall": round(len(detected) / len(keys), 3),
            "diagnosedCorrectly": len(correct),
            "diagnosisAccuracy": round(len(correct) / len(detected), 3) if detected else None,
        }
    false_positives = [k for k in flagged if k not in positives]
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "flagged": len(flagged),
        "positives": len(positives),
        "truePositives": len(tp),
        "falsePositives": len(false_positives),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "perKind": per_kind,
        "recoveredFlagged": sum(1 for k, v in labels.items() if v == "recovered" and k in flagged),
    }
