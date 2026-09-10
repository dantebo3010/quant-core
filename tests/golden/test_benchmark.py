"""Golden anchors for quant_core.evaluation.benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.evaluation.benchmark import (
    alpha_beta,
    capture_ratios,
    downside_deviation,
    information_ratio,
    legacy_alpha_beta,
    legacy_capture_ratios,
    legacy_treynor_ratio,
    recovery_time,
    relative_drawdown,
    rolling_beta,
    tail_ratio,
    treynor_ratio,
    ulcer_index,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def _strat_bench(seed, n=120):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    bench = pd.Series(rng.normal(0.0004, 0.012, size=n), index=dates)
    strat = bench * 0.7 + rng.normal(0.0, 0.006, size=n)
    strat.index = dates
    return strat, bench


def _prices(seed, n=100):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n))), index=dates)


def test_golden_alpha_beta():
    strat, bench = _strat_bench(501)
    result = alpha_beta(strat, bench, periods_per_year=252, min_observations=10)
    assert_golden("evaluation.alpha_beta", {"seed": [501]}, list(result), rtol=RTOL, atol=ATOL)


def test_golden_information_ratio():
    strat, bench = _strat_bench(502)
    result = information_ratio(strat, bench, periods_per_year=252)
    assert_golden(
        "evaluation.information_ratio", {"seed": [502]}, list(result), rtol=RTOL, atol=ATOL
    )


def test_golden_capture_ratios():
    strat, bench = _strat_bench(503)
    result = capture_ratios(strat, bench)
    assert_golden("evaluation.capture_ratios", {"seed": [503]}, list(result), rtol=RTOL, atol=ATOL)


def test_golden_treynor_ratio():
    strat, bench = _strat_bench(504)
    result = treynor_ratio(strat, bench, periods_per_year=252, min_observations=10)
    assert_golden("evaluation.treynor_ratio", {"seed": [504]}, result, rtol=RTOL, atol=ATOL)


def test_golden_rolling_beta():
    strat, bench = _strat_bench(505, n=150)
    result = rolling_beta(strat, bench, window=60)
    assert_golden("evaluation.rolling_beta", {"seed": [505]}, result, rtol=RTOL, atol=ATOL)


def test_golden_relative_drawdown():
    strat, bench = _strat_bench(506)
    result = relative_drawdown(strat, bench)
    assert_golden("evaluation.relative_drawdown", {"seed": [506]}, result, rtol=RTOL, atol=ATOL)


def test_golden_ulcer_index():
    prices = _prices(507)
    result = ulcer_index(prices, window=14)
    assert_golden("evaluation.ulcer_index", {"seed": [507]}, result, rtol=RTOL, atol=ATOL)


def test_golden_tail_ratio():
    rng = np.random.default_rng(508)
    returns = pd.Series(rng.normal(0.0, 0.02, size=100))
    result = tail_ratio(returns)
    assert_golden("evaluation.tail_ratio", {"seed": [508]}, result, rtol=RTOL, atol=ATOL)


def test_golden_downside_deviation():
    rng = np.random.default_rng(509)
    returns = pd.Series(rng.normal(0.0, 0.02, size=100))
    result = downside_deviation(returns, periods_per_year=252)
    assert_golden("evaluation.downside_deviation", {"seed": [509]}, result, rtol=RTOL, atol=ATOL)


def test_golden_recovery_time():
    prices = _prices(510)
    result = recovery_time(prices)
    assert_golden(
        "evaluation.recovery_time",
        {"seed": [510]},
        [
            float(result["max_recovery_days"]),
            float(result["current_recovery_days"]),
            float(result["in_drawdown"]),
        ],
        rtol=RTOL,
        atol=ATOL,
    )


# The legacy_* functions exist precisely to preserve the source repository's
# original (and in two cases known-wrong) formulas after the corrected
# versions replaced them -- see catalog.yaml's notes on alpha_beta and
# capture_ratios. Anchoring them matters more than for an ordinary
# function: their whole value is that they keep reproducing an *old*
# number, so silent drift in them would defeat their only purpose.
def _legacy_pair(series_factory):
    # The strategy is deliberately correlated with the benchmark (beta
    # around 0.9 plus idiosyncratic noise). Two independent random walks
    # give a negative beta, and legacy_treynor_ratio short-circuits to 0.0
    # whenever beta <= 0 -- that anchor would freeze the guard clause, not
    # the formula it exists to preserve.
    benchmark = series_factory(160, seed=902).pct_change().dropna()
    noise = series_factory(160, seed=901).pct_change().dropna()
    strategy = 0.9 * benchmark + 0.4 * noise
    return strategy, benchmark


def test_golden_legacy_alpha_beta(series_factory):
    strategy, benchmark = _legacy_pair(series_factory)
    alpha, beta = legacy_alpha_beta(strategy, benchmark, periods_per_year=252, min_observations=20)
    assert_golden("evaluation.legacy_alpha", {"seed": [901, 902]}, alpha, rtol=RTOL, atol=ATOL)
    assert_golden("evaluation.legacy_beta", {"seed": [901, 902]}, beta, rtol=RTOL, atol=ATOL)


def test_golden_legacy_capture_ratios(series_factory):
    strategy, benchmark = _legacy_pair(series_factory)
    up, down = legacy_capture_ratios(strategy, benchmark)
    assert_golden("evaluation.legacy_up_capture", {"seed": [901, 902]}, up, rtol=RTOL, atol=ATOL)
    assert_golden(
        "evaluation.legacy_down_capture", {"seed": [901, 902]}, down, rtol=RTOL, atol=ATOL
    )


def test_golden_legacy_treynor_ratio(series_factory):
    strategy, benchmark = _legacy_pair(series_factory)
    value = legacy_treynor_ratio(strategy, benchmark, periods_per_year=252, min_observations=20)
    assert_golden("evaluation.legacy_treynor", {"seed": [901, 902]}, value, rtol=RTOL, atol=ATOL)
