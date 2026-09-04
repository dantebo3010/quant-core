"""Property tests for quant_core.evaluation.performance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.performance import (
    cumulative_nav,
    drawdown_series,
    max_drawdown,
    simple_returns,
    win_rate,
)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_max_drawdown_always_nonpositive(seed):
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(0.0005, 0.02, size=150))
    assert max_drawdown(returns, method="geometric") <= 0.0
    assert max_drawdown(returns, method="arithmetic") <= 0.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_drawdown_series_bounded_at_zero(seed):
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(0.0, 0.02, size=100))
    nav = cumulative_nav(returns)
    result = drawdown_series(nav)
    assert (result.series.dropna() <= 1e-12).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_win_rate_bounded_0_1(seed):
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(size=100))
    r = win_rate(returns)
    assert 0.0 <= r <= 1.0


def test_all_positive_returns_zero_drawdown():
    returns = pd.Series([0.01, 0.02, 0.005, 0.03])
    assert max_drawdown(returns, method="geometric") == pytest.approx(0.0, abs=1e-12)


def test_cumulative_nav_monotonic_under_all_positive_returns():
    returns = pd.Series([0.01, 0.02, 0.03])
    nav = cumulative_nav(returns)
    assert (nav.diff().dropna() > 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_simple_returns_reconstructs_price_ratio(seed):
    rng = np.random.default_rng(seed)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=50))))
    r = simple_returns(prices).dropna()
    reconstructed = prices.iloc[0] * (1 + r).cumprod()
    np.testing.assert_allclose(reconstructed.to_numpy(), prices.iloc[1:].to_numpy(), rtol=1e-8)
