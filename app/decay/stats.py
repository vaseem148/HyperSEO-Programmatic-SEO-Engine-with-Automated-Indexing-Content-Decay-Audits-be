"""Small, dependency-free statistics used by the decay detector (numpy only)."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


def theil_sen(values: F64) -> float:
    """Median of pairwise slopes (robust trend per step)."""
    n = len(values)
    if n < 2:
        return 0.0
    i, j = np.triu_indices(n, k=1)
    slopes = (values[j] - values[i]) / (j - i)
    return float(np.median(slopes))


@dataclass(frozen=True)
class MannKendall:
    s: int
    z: float
    p_decreasing: float  # one-sided p-value for a decreasing trend


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def mann_kendall(values: F64) -> MannKendall:
    """Mann-Kendall trend test with the tie-corrected variance and continuity correction."""
    n = len(values)
    if n < 4:
        return MannKendall(0, 0.0, 1.0)
    i, j = np.triu_indices(n, k=1)
    s = int(np.sign(values[j] - values[i]).sum())
    _, counts = np.unique(values, return_counts=True)
    ties = counts[counts > 1]
    var = (n * (n - 1) * (2 * n + 5) - float((ties * (ties - 1) * (2 * ties + 5)).sum())) / 18.0
    if var <= 0:
        return MannKendall(s, 0.0, 1.0)
    if s > 0:
        z = (s - 1) / math.sqrt(var)
    elif s < 0:
        z = (s + 1) / math.sqrt(var)
    else:
        z = 0.0
    return MannKendall(s, z, _norm_cdf(z))


@dataclass(frozen=True)
class Changepoint:
    index: int | None
    gain: float  # 1 - SSE(two segments) / SSE(one segment)
    mean_before: float
    mean_after: float


def single_changepoint(values: F64, min_segment: int = 14) -> Changepoint:
    """Best single mean-shift split by sum of squared errors (exact, O(n) with prefix sums)."""
    n = len(values)
    if n < 2 * min_segment:
        return Changepoint(None, 0.0, 0.0, 0.0)
    total = float(((values - values.mean()) ** 2).sum())
    if total <= 1e-12:
        return Changepoint(None, 0.0, float(values.mean()), float(values.mean()))
    csum = np.concatenate([[0.0], np.cumsum(values)])
    csq = np.concatenate([[0.0], np.cumsum(values**2)])
    k = np.arange(min_segment, n - min_segment + 1)
    left_n, right_n = k, n - k
    left_sum, right_sum = csum[k], csum[n] - csum[k]
    left_sse = csq[k] - left_sum**2 / left_n
    right_sse = (csq[n] - csq[k]) - right_sum**2 / right_n
    sse = left_sse + right_sse
    best = int(np.argmin(sse))
    split = int(k[best])
    return Changepoint(
        index=split,
        gain=float(1.0 - sse[best] / total),
        mean_before=float(left_sum[best] / left_n[best]),
        mean_after=float(right_sum[best] / right_n[best]),
    )


def rolling_sum(values: F64, window: int) -> F64:
    if len(values) < window:
        return np.array([values.sum()]) if len(values) else np.zeros(0)
    csum = np.concatenate([[0.0], np.cumsum(values)])
    return csum[window:] - csum[:-window]  # type: ignore[no-any-return]
