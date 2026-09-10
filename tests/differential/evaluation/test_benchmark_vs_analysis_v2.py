"""Differential tests against analysis_v2/backtesting/risk_benchmark.py,
risk_drawdown.py, and risk_volatility.py -- the B12 oracle sources. See
docs/migration/inventory.md section 3, B12.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.benchmark import (
    downside_deviation,
    information_ratio,
    legacy_alpha_beta,
    legacy_capture_ratios,
    legacy_treynor_ratio,
    recovery_time,
    relative_drawdown,
    rolling_beta,
    tail_ratio,
    ulcer_index,
)
from tests.differential._oracles import require_analysis_v2_dotted, require_analysis_v2_module


@pytest.fixture
def risk_benchmark():
    return require_analysis_v2_module("analysis_v2/backtesting/risk_benchmark.py")


@pytest.fixture
def risk_drawdown():
    return require_analysis_v2_dotted("analysis_v2.backtesting.risk_drawdown")


@pytest.fixture
def risk_volatility():
    return require_analysis_v2_dotted("analysis_v2.backtesting.risk_volatility")


def _strat_bench(seed=1, n=120):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    bench = pd.Series(rng.normal(0.0004, 0.012, size=n), index=dates)
    strat = bench * 0.7 + rng.normal(0.0, 0.006, size=n)
    strat.index = dates
    return strat, bench


def _prices(seed=1, n=100):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n))), index=dates)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_alpha_beta_matches_source(risk_benchmark, seed):
    strat, bench = _strat_bench(seed)
    got = legacy_alpha_beta(
        strat,
        bench,
        periods_per_year=252,
        min_observations=10,
        risk_free=0.03,
    )
    want = risk_benchmark.calculate_alpha_beta(strat, bench, 252, 0.03)
    np.testing.assert_allclose(got, want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_information_ratio_matches_source(risk_benchmark, seed):
    strat, bench = _strat_bench(seed)
    got = information_ratio(strat, bench, periods_per_year=252)
    want = risk_benchmark.calculate_information_ratio(strat, bench, 252)
    np.testing.assert_allclose(got, want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_legacy_capture_ratios_matches_source(risk_benchmark, seed):
    strat, bench = _strat_bench(seed)
    got = legacy_capture_ratios(strat, bench)
    want = risk_benchmark.calculate_capture_ratios(strat, bench)
    np.testing.assert_allclose(got, want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_treynor_ratio_matches_source(risk_benchmark, seed):
    strat, bench = _strat_bench(seed)
    got = legacy_treynor_ratio(
        strat,
        bench,
        periods_per_year=252,
        min_observations=10,
        risk_free=0.03,
    )
    want = risk_benchmark.calculate_treynor_ratio(strat, bench, 252, 0.03)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rolling_beta_matches_source(risk_benchmark, seed):
    strat, bench = _strat_bench(seed, n=150)
    got = rolling_beta(strat, bench, window=60)
    want = risk_benchmark.calculate_rolling_beta(strat, bench, 60)
    np.testing.assert_allclose(
        got.to_numpy(dtype=float), want.to_numpy(dtype=float), equal_nan=True
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_relative_drawdown_matches_source(risk_benchmark, seed):
    strat, bench = _strat_bench(seed)
    got = relative_drawdown(strat, bench)
    want = risk_benchmark.calculate_relative_drawdown(strat, bench)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ulcer_index_matches_source(risk_drawdown, seed):
    prices = _prices(seed)
    got = ulcer_index(prices, window=14)
    want = risk_drawdown.calculate_ulcer_index(prices, 14)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_recovery_time_matches_source(risk_drawdown, seed):
    prices = _prices(seed)
    got = recovery_time(prices)
    want = risk_drawdown.compute_recovery_time(prices)
    assert got == want


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tail_ratio_matches_source(risk_volatility, seed):
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(0.0, 0.02, size=100))
    got = tail_ratio(returns)
    want = risk_volatility.calculate_tail_ratio(returns)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_downside_deviation_matches_source(risk_volatility, seed):
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(0.0, 0.02, size=100))
    got = downside_deviation(returns, periods_per_year=252)
    want = risk_volatility.calculate_downside_deviation(returns)
    assert got == pytest.approx(want)
