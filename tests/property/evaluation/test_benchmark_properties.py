"""Property tests for quant_core.evaluation.benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.benchmark import (
    capture_ratios,
    downside_deviation,
    information_ratio,
    relative_drawdown,
    tail_ratio,
    ulcer_index,
)


def _returns(seed, n=120, scale=0.015):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(rng.normal(0.0003, scale, size=n), index=dates)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_relative_drawdown_nonnegative(seed):
    strat = _returns(seed)
    bench = _returns(seed + 100)
    assert relative_drawdown(strat, bench) >= 0.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_information_ratio_zero_when_strategy_equals_benchmark(seed):
    strat = _returns(seed)
    ir, te = information_ratio(strat, strat, periods_per_year=252)
    assert te == pytest.approx(0.0, abs=1e-10)
    assert ir == 0.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_downside_deviation_nonnegative(seed):
    returns = _returns(seed)
    assert downside_deviation(returns, periods_per_year=252) >= 0.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ulcer_index_nonnegative(seed):
    rng = np.random.default_rng(seed)
    prices = pd.Series(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=100))),
        index=pd.bdate_range("2024-01-02", periods=100),
    )
    assert ulcer_index(prices) >= 0.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_tail_ratio_nonnegative(seed):
    returns = _returns(seed, n=100)
    assert tail_ratio(returns) >= 0.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_capture_ratios_scale_linearly_with_strategy(seed):
    strat = _returns(seed)
    bench = _returns(seed + 50)
    up1, down1 = capture_ratios(strat, bench)
    up2, down2 = capture_ratios(2.0 * strat, bench)
    assert up2 == pytest.approx(2.0 * up1)
    assert down2 == pytest.approx(2.0 * down1)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_downside_deviation_zero_when_returns_never_below_threshold(seed):
    returns = pd.Series(np.abs(_returns(seed).to_numpy()) + 0.001)
    assert downside_deviation(returns, periods_per_year=252, threshold=0.0) == 0.0
