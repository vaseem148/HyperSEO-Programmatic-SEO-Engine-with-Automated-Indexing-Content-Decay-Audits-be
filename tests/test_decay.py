"""Decay detection: the statistics, the simulator's determinism, and measured accuracy."""

import numpy as np
import pytest

from app.decay.did import LAG, POST, PRE, did, match_controls
from app.decay.stats import mann_kendall, single_changepoint, theil_sen
from app.modules.audits.service import csv_safe
from app.sim.core import Scenario, simulate
from app.sim.harness import AS_OF, aggregate, build_site, run


def test_mann_kendall_and_theil_sen() -> None:
    rng = np.random.default_rng(3)
    falling = 100 - 4 * np.arange(16) + rng.normal(0, 3, 16)
    flat = 100 + rng.normal(0, 3, 16)
    assert mann_kendall(falling).p_decreasing < 0.001
    assert theil_sen(falling) == pytest.approx(-4, abs=0.6)
    assert mann_kendall(flat).p_decreasing > 0.05
    assert mann_kendall(np.full(16, 5.0)).p_decreasing == 1.0  # all ties: no trend


def test_changepoint_finds_the_drop() -> None:
    rng = np.random.default_rng(4)
    values = np.concatenate([rng.normal(50, 4, 120), rng.normal(25, 4, 60)])
    found = single_changepoint(values)
    assert found.index is not None
    assert abs(found.index - 120) <= 2
    assert found.gain > 0.8
    assert found.mean_after < found.mean_before
    assert single_changepoint(np.ones(10)).index is None


# -- simulator -------------------------------------------------------------------------------------


def test_simulation_is_identical_in_one_run_or_in_chunks() -> None:
    site, _ = build_site(seed=9, pages=30)
    end = AS_OF.toordinal()
    scenario = [Scenario(site[0].key, "ranking_loss", end - 40, 9.0)]
    whole = simulate(site, scenario, [], end - 89, end, 9)
    first = simulate(site, scenario, [], end - 89, end - 50, 9)
    second = simulate(site, scenario, [], end - 49, end, 9)
    assert np.array_equal(whole.clicks, np.concatenate([first.clicks, second.clicks], axis=2))
    assert np.array_equal(
        whole.impressions, np.concatenate([first.impressions, second.impressions], axis=2)
    )
    other = simulate(site, scenario, [], end - 89, end, 10)
    assert not np.array_equal(whole.clicks, other.clicks)


# -- detector accuracy -----------------------------------------------------------------------------


def test_detector_precision_and_recall_over_several_sites() -> None:
    """The README's 20-site evaluation in miniature. Floors sit below the measured values
    (precision 0.98, recall 0.75) so a real regression fails but sampling noise does not."""
    seeds = range(6)
    result = aggregate([run(seed, pages=200) for seed in seeds])
    assert result["precision"] >= 0.92, result
    assert result["recall"] >= 0.65, result
    assert result["recoveredFlagged"] == 0
    ranking = result["perKind"]["ranking_loss"]
    assert ranking["detected"] / ranking["pages"] >= 0.85
    assert ranking["correct"] / ranking["detected"] >= 0.9


def test_cohort_control_is_what_prevents_market_wide_false_alarms() -> None:
    with_control = aggregate([run(seed, pages=200) for seed in range(3)])
    without = aggregate([run(seed, pages=200, use_cohort=False) for seed in range(3)])
    assert without["precision"] < 0.6 < with_control["precision"]


# -- difference in differences ---------------------------------------------------------------------


def _window(rng: np.random.Generator, level: float, after: float) -> np.ndarray:
    mean = np.concatenate([np.full(PRE, level), np.full(LAG + POST, after)])
    return rng.poisson(mean).astype(np.float64)


def test_did_measures_uplift_and_ignores_market_moves() -> None:
    rng = np.random.default_rng(5)
    # The whole market falls 20%; the refreshed page gains 50% on top of that.
    controls = {f"c{i}": _window(rng, 30, 24) for i in range(5)}
    lifted = did(_window(rng, 30, 36), controls)
    assert lifted is not None
    assert lifted.uplift == pytest.approx(0.5, abs=0.15)
    assert lifted.ci_low > 0
    assert lifted.recovered
    flat = did(_window(rng, 30, 24), controls)
    assert flat is not None
    assert flat.ci_low < 0.05
    assert not flat.recovered


def test_controls_are_matched_on_level_and_trend() -> None:
    days = np.arange(PRE, dtype=np.float64)
    treated = 20 + 0 * days
    candidates = {"same": 21 + 0 * days, "huge": 400 + 0 * days, "falling": 40 - 1.4 * days}
    assert match_controls(treated, candidates, k=1) == ["same"]


@pytest.mark.parametrize("value", ["=1+1", "+cmd", "-2", "@SUM(A1)", "\t=1", "\r=1"])
def test_csv_cells_cannot_become_formulas(value: str) -> None:
    assert csv_safe(value) == "'" + value
    assert csv_safe("Apartments") == "Apartments"
