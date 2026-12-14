"""Property tests for quant_core.backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.backtest.vectorized import backtest_weights


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_backtest_weights_zero_weights_gives_zero_returns(seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=20, freq="D")
    weights = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    returns = pd.DataFrame(rng.normal(size=(20, 2)) * 0.01, index=idx, columns=["A", "B"])
    result = backtest_weights(weights, returns, lag=0)
    assert (result.gross_returns == 0.0).all()
    assert (result.nav == 1.0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_backtest_weights_lag_shifts_returns_by_exactly_lag(seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=15, freq="D")
    weights = pd.DataFrame(rng.dirichlet(np.ones(3), size=15), index=idx, columns=["A", "B", "C"])
    returns = pd.DataFrame(rng.normal(size=(15, 3)) * 0.01, index=idx, columns=["A", "B", "C"])
    lag1 = backtest_weights(weights, returns, lag=1)
    # lag1's return at t equals the weight from t-1 applied to t's return:
    # lag1.gross_returns.iloc[t] == (weights.iloc[t-1] * returns.iloc[t]).sum()
    for t in range(1, 15):
        expected = (weights.iloc[t - 1] * returns.iloc[t]).sum()
        assert lag1.gross_returns.iloc[t] == pytest.approx(expected)
