"""Property tests for quant_core.factors.construction / combine.

Includes the axis-polymorphism invariant from
tests/property/indicators/test_axis_polymorphism.py
(docs/migration/factor-core-plan.md decision D1): f(panel)[col] ==
f(panel[col]) for every column, for every function in this module that
accepts Panel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.combine import combine_factors
from quant_core.factors.construction import (
    amihud_illiquidity,
    momentum,
    realized_volatility,
    reversal,
    value_ratio,
)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_reversal_is_negative_momentum_random(ohlc_factory, seed):
    close = ohlc_factory(60, seed=seed)["close"]
    lhs = reversal(close, window=10)
    rhs = -momentum(close, window=10)
    np.testing.assert_allclose(lhs.to_numpy(), rhs.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_realized_volatility_never_negative(ohlc_factory, seed):
    returns = ohlc_factory(60, seed=seed)["close"].pct_change()
    result = realized_volatility(returns, window=10, ddof=1, periods_per_year=None).dropna()
    assert (result >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_amihud_illiquidity_never_negative(ohlc_factory, seed):
    df = ohlc_factory(60, seed=seed)
    returns = df["close"].pct_change()
    result = amihud_illiquidity(returns, df["volume"], window=10).dropna()
    assert (result >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_momentum_scale_invariance(ohlc_factory, seed):
    """momentum is a ratio of prices, so scaling every price by a positive
    constant must not change it."""
    close = ohlc_factory(60, seed=seed)["close"]
    lhs = momentum(close * 7.0, window=10)
    rhs = momentum(close, window=10)
    np.testing.assert_allclose(lhs.to_numpy(), rhs.to_numpy(), rtol=1e-10, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2])
def test_combine_two_equal_factors_reproduces_either(panel_factory, seed):
    a = panel_factory(20, 5, seed=seed)
    result = combine_factors({"a": a, "b": a})
    np.testing.assert_allclose(result.to_numpy(), a.to_numpy(), equal_nan=True)


# --- axis polymorphism: f(panel)[col] == f(panel[col]) ---


def _assert_matches(panel_col: pd.Series, series_result: pd.Series) -> None:
    a, b = panel_col.to_numpy(dtype=float), series_result.to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2])
def test_momentum_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(50, 3, seed=seed)["close"]
    panel_result = momentum(close, window=10, skip=2)
    for col in close.columns:
        _assert_matches(panel_result[col], momentum(close[col], window=10, skip=2))


@pytest.mark.parametrize("seed", [1, 2])
def test_reversal_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(50, 3, seed=seed)["close"]
    panel_result = reversal(close, window=8)
    for col in close.columns:
        _assert_matches(panel_result[col], reversal(close[col], window=8))


@pytest.mark.parametrize("seed", [1, 2])
def test_realized_volatility_column_independent(panel_ohlc_factory, seed):
    returns = panel_ohlc_factory(50, 3, seed=seed)["close"].pct_change()
    panel_result = realized_volatility(returns, window=8, ddof=1, periods_per_year=252)
    for col in returns.columns:
        _assert_matches(
            panel_result[col],
            realized_volatility(returns[col], window=8, ddof=1, periods_per_year=252),
        )


@pytest.mark.parametrize("seed", [1, 2])
def test_amihud_illiquidity_column_independent(panel_ohlc_factory, seed):
    panels = panel_ohlc_factory(50, 3, seed=seed)
    returns = panels["close"].pct_change()
    volume = panels["volume"]
    panel_result = amihud_illiquidity(returns, volume, window=8)
    for col in returns.columns:
        _assert_matches(panel_result[col], amihud_illiquidity(returns[col], volume[col], window=8))


@pytest.mark.parametrize("seed", [1, 2])
def test_value_ratio_column_independent(panel_ohlc_factory, seed):
    panels = panel_ohlc_factory(50, 3, seed=seed)
    panel_result = value_ratio(panels["close"], panels["volume"])
    for col in panels["close"].columns:
        _assert_matches(panel_result[col], value_ratio(panels["close"][col], panels["volume"][col]))


@pytest.mark.parametrize("seed", [1, 2])
def test_combine_factors_column_independent(panel_ohlc_factory, seed):
    panels = panel_ohlc_factory(50, 3, seed=seed)
    factors = {"close": panels["close"], "volume": panels["volume"]}
    panel_result = combine_factors(factors, weights={"close": 2.0, "volume": 1.0})
    for col in panels["close"].columns:
        series_factors = {name: p[col] for name, p in factors.items()}
        series_result = combine_factors(series_factors, weights={"close": 2.0, "volume": 1.0})
        _assert_matches(panel_result[col], series_result)
