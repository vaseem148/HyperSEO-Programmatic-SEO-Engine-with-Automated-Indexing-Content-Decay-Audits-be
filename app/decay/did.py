"""Refresh impact: difference-in-differences against matched untouched pages.

Treated page: the refreshed page. Controls: up to k pages of the same template and locale that
were not refreshed and have no open task, matched on pre-period level (log clicks) and pre-trend.

    uplift = (post_t / pre_t) / (post_c / pre_c) - 1

Windows: 28 days before the refresh (pre), a 7-day lag for recrawl, then 28 days (post). The 95%
interval comes from a block bootstrap over weeks (whole weeks are resampled, keeping weekday
patterns and short-range autocorrelation intact). A task counts as recovered when the interval's
lower bound is above zero and the point estimate is at least +10%.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

PRE = 28
LAG = 7
POST = 28
MIN_UPLIFT = 0.10


@dataclass
class DidResult:
    uplift: float
    ci_low: float
    ci_high: float
    recovered: bool
    treated_pre: float
    treated_post: float
    control_pre: float
    control_post: float
    controls: list[str]
    series: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "uplift": round(self.uplift, 4),
            "ciLow": round(self.ci_low, 4),
            "ciHigh": round(self.ci_high, 4),
            "recovered": self.recovered,
            "treatedPre": round(self.treated_pre, 2),
            "treatedPost": round(self.treated_post, 2),
            "controlPre": round(self.control_pre, 2),
            "controlPost": round(self.control_post, 2),
            "controls": self.controls,
            "series": self.series,
            "method": "diff-in-diff vs matched same-template pages, weekly block bootstrap (1000)",
        }


def match_controls(treated: F64, candidates: dict[str, F64], k: int = 5) -> list[str]:
    """Nearest candidates on (log pre level, pre trend). Arrays cover the pre window only."""

    def features(values: F64) -> tuple[float, float]:
        half = len(values) // 2
        level = float(np.log1p(values.mean()))
        trend = float(np.log1p(values[half:].mean()) - np.log1p(values[:half].mean()))
        return level, trend

    t_level, t_trend = features(treated)
    scored = []
    for key, values in candidates.items():
        if values.sum() < 10:
            continue
        level, trend = features(values)
        scored.append(((level - t_level) ** 2 + 2.0 * (trend - t_trend) ** 2, key))
    scored.sort()
    return [key for _, key in scored[:k]]


def did(
    treated: F64,
    controls: dict[str, F64],
    *,
    seed: int = 7,
    reps: int = 1000,
    day_labels: Sequence[str] | None = None,
) -> DidResult | None:
    """`treated` and each control cover PRE + LAG + POST days (refresh day = index PRE)."""
    span = PRE + LAG + POST
    if len(treated) != span or not controls:
        return None
    keys = list(controls)
    c = np.vstack([controls[k] for k in keys])
    t_pre, t_post = treated[:PRE], treated[PRE + LAG :]
    c_pre, c_post = c[:, :PRE], c[:, PRE + LAG :]
    if t_pre.sum() <= 0 or c_pre.sum() <= 0:
        return None

    def uplift(tp: F64, tq: F64, cp: F64, cq: F64) -> float:
        ratio_t = tq.sum() / max(tp.sum(), 1e-9)
        ratio_c = cq.sum() / max(cp.sum(), 1e-9)
        return float(ratio_t / max(ratio_c, 1e-9) - 1.0)

    point = uplift(t_pre, t_post, c_pre, c_post)
    rng = np.random.default_rng(seed)
    weeks = PRE // 7
    t_pre_w, t_post_w = t_pre.reshape(weeks, 7), t_post.reshape(weeks, 7)
    c_pre_w = c_pre.reshape(len(keys), weeks, 7)
    c_post_w = c_post.reshape(len(keys), weeks, 7)
    samples = np.empty(reps)
    for r in range(reps):
        pre_idx = rng.integers(0, weeks, weeks)
        post_idx = rng.integers(0, weeks, weeks)
        ctrl_idx = rng.integers(0, len(keys), len(keys))
        samples[r] = uplift(
            t_pre_w[pre_idx],
            t_post_w[post_idx],
            c_pre_w[ctrl_idx][:, pre_idx],
            c_post_w[ctrl_idx][:, post_idx],
        )
    low, high = (float(x) for x in np.percentile(samples, [2.5, 97.5]))
    scale = t_pre.mean() / max(c_pre.mean(), 1e-9)
    control_mean = c.mean(axis=0) * scale
    labels = list(day_labels) if day_labels is not None else [str(i) for i in range(span)]
    series = [
        {
            "day": labels[i],
            "treated": float(treated[i]),
            "control": round(float(control_mean[i]), 2),
            "phase": "pre" if i < PRE else "lag" if i < PRE + LAG else "post",
        }
        for i in range(span)
    ]
    return DidResult(
        uplift=point,
        ci_low=low,
        ci_high=high,
        recovered=low > 0 and point >= MIN_UPLIFT,
        treated_pre=float(t_pre.mean()),
        treated_post=float(t_post.mean()),
        control_pre=float(c_pre.mean()),
        control_post=float(c_post.mean()),
        controls=keys,
        series=series,
    )
