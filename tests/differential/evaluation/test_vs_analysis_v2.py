"""Differential tests against both analysis_v2/core/metrics.py and
analysis_v2/evaluation/robustness/metrics_daily.py -- the two sources that
disagreed on annualized-return compounding (docs/migration/inventory.md
B2). Each quant_core method= choice is checked against its corresponding
source, so both historical baselines remain reproducible.
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant_core.evaluation.performance import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    turnover,
    win_rate,
)
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def core_metrics():
    return require_analysis_v2_module("analysis_v2/core/metrics.py")


@pytest.fixture
def metrics_daily():
    return require_analysis_v2_module("analysis_v2/evaluation/robustness/metrics_daily.py")


@pytest.fixture
def legacy_backtesting_metrics():
    return require_analysis_v2_module("analysis_v2/backtesting/metrics.py")


def test_annualized_return_arithmetic_matches_core_metrics(core_metrics, rng):
    returns = pd.Series(rng.normal(0.001, 0.01, size=120))
    ours = annualized_return(returns, periods_per_year=252, method="arithmetic")
    theirs = core_metrics.annualized_return(returns, 252)
    assert ours == pytest.approx(theirs)


def test_annualized_return_geometric_matches_metrics_daily(metrics_daily, rng):
    returns = pd.Series(rng.normal(0.001, 0.01, size=120))
    ours = annualized_return(returns, periods_per_year=252, method="geometric")
    theirs = metrics_daily.compute_annualized_return(returns, 252)
    assert ours == pytest.approx(theirs)


def test_annualized_volatility_matches_core_metrics(core_metrics, rng):
    returns = pd.Series(rng.normal(0.001, 0.01, size=120))
    ours = annualized_volatility(returns, periods_per_year=252, ddof=0)
    theirs = core_metrics.annualized_vol(returns, 252)
    assert ours == pytest.approx(theirs)


def test_sharpe_arithmetic_matches_core_metrics(core_metrics, rng):
    returns = pd.Series(rng.normal(0.001, 0.01, size=120))
    ours = sharpe_ratio(returns, periods_per_year=252, method="arithmetic")
    theirs = core_metrics.sharpe_ratio(returns, 252)
    assert ours == pytest.approx(theirs)


def test_sharpe_geometric_matches_metrics_daily(metrics_daily, rng):
    returns = pd.Series(rng.normal(0.001, 0.01, size=120))
    ours = sharpe_ratio(returns, periods_per_year=252, method="geometric")
    theirs = metrics_daily.compute_sharpe(returns, freq=252)
    assert ours == pytest.approx(theirs)


def test_sortino_matches_metrics_daily(metrics_daily, rng):
    returns = pd.Series(rng.normal(0.001, 0.02, size=200))
    ours = sortino_ratio(returns, periods_per_year=252)
    theirs = metrics_daily.compute_sortino(returns, freq=252)
    assert ours == pytest.approx(theirs)


def test_max_drawdown_geometric_matches_metrics_daily(metrics_daily, rng):
    returns = pd.Series(rng.normal(0.0, 0.02, size=200))
    ours = max_drawdown(returns, method="geometric")
    theirs = metrics_daily.compute_max_drawdown(returns)
    assert ours == pytest.approx(theirs)


def test_max_drawdown_arithmetic_matches_core_metrics(core_metrics, rng):
    returns = pd.Series(rng.normal(0.0, 0.02, size=200))
    ours = max_drawdown(returns, method="arithmetic")
    theirs = core_metrics.max_drawdown(returns, method="arithmetic")
    assert ours == pytest.approx(theirs)


def test_calmar_ratio_matches_metrics_daily(metrics_daily, rng):
    returns = pd.Series(rng.normal(0.001, 0.02, size=200))
    ours = calmar_ratio(returns, periods_per_year=252)
    theirs = metrics_daily.compute_calmar(returns, freq=252)
    assert ours == pytest.approx(theirs)


def test_win_rate_matches_metrics_daily(metrics_daily, rng):
    returns = pd.Series(rng.normal(0.0, 0.02, size=100))
    assert win_rate(returns) == pytest.approx(metrics_daily.compute_win_rate(returns))


def test_turnover_matches_backtesting_metrics(legacy_backtesting_metrics, rng):
    weights = pd.DataFrame(rng.uniform(0, 1, size=(10, 5)))
    ours = turnover(weights)
    theirs = legacy_backtesting_metrics.calculate_turnover(weights)
    assert ours == pytest.approx(theirs)
