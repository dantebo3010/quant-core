from __future__ import annotations

import pandas as pd
import pytest

from quant_core.backtest.vectorized import backtest_weights, rebalance_backtest


def test_backtest_weights_lag_1_no_lookahead():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0], "B": [0.0, 0.0, 1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.4], "B": [0.5, 0.6, 0.7, 0.8]}, index=idx)
    result = backtest_weights(weights, returns, lag=1)
    # period 0: no prior weight -> shifted is 0 -> gross return 0
    assert result.gross_returns.iloc[0] == pytest.approx(0.0)
    # period 1: uses period-0 weight (A=1) applied to period-1 return (A=0.2)
    assert result.gross_returns.iloc[1] == pytest.approx(0.2)
    # period 2: uses period-1 weight (A=1) applied to period-2 return (A=0.3)
    assert result.gross_returns.iloc[2] == pytest.approx(0.3)
    # period 3: uses period-2 weight (B=1) applied to period-3 return (B=0.8)
    assert result.gross_returns.iloc[3] == pytest.approx(0.8)


def test_backtest_weights_lag_0_is_immediate():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 0.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.2]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    assert result.gross_returns.iloc[0] == pytest.approx(0.1)
    assert result.gross_returns.iloc[1] == pytest.approx(0.0)


def test_backtest_weights_turnover_hand_computed():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    weights = pd.DataFrame({"A": [1.0, 0.5, 0.5], "B": [0.0, 0.5, 0.5]}, index=idx)
    returns = pd.DataFrame({"A": [0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    # period 0: no prior period to diff against (matches
    # evaluation.performance.turnover's own convention of dropping the
    # first, undefined row rather than diffing from an assumed zero).
    assert result.turnover.iloc[0] == pytest.approx(0.0)
    # period 1: diff [0.5-1, 0.5-0] = [-0.5, 0.5] -> abs sum 1.0 / 2 = 0.5
    assert result.turnover.iloc[1] == pytest.approx(0.5)
    # period 2: no change -> turnover 0
    assert result.turnover.iloc[2] == pytest.approx(0.0)


def test_backtest_weights_applies_cost_model():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.1]}, index=idx)

    def flat_cost(turnover):
        return turnover * 0.01

    result = backtest_weights(weights, returns, lag=0, cost_model=flat_cost)
    expected_costs = result.turnover * 0.01
    pd.testing.assert_series_equal(result.net_returns, result.gross_returns - expected_costs, check_names=False)


def test_backtest_weights_nav_is_cumulative_nav_of_net_returns():
    from quant_core.evaluation.performance import cumulative_nav

    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, -0.05, 0.02]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    pd.testing.assert_series_equal(result.nav, cumulative_nav(result.net_returns), check_names=False)


def test_backtest_weights_rejects_mismatched_index():
    weights = pd.DataFrame({"A": [1.0]}, index=pd.date_range("2024-01-01", periods=1))
    returns = pd.DataFrame({"A": [0.1]}, index=pd.date_range("2024-01-02", periods=1))
    with pytest.raises(ValueError):
        backtest_weights(weights, returns)


def test_backtest_weights_rejects_mismatched_columns():
    idx = pd.date_range("2024-01-01", periods=1)
    weights = pd.DataFrame({"A": [1.0]}, index=idx)
    returns = pd.DataFrame({"B": [0.1]}, index=idx)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns)


def test_rebalance_backtest_holds_between_rebalances():
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    prices = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15], "B": [10, 10, 10, 10, 10, 10]}, index=idx, dtype=float)
    target_weights = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[idx[0]])
    result = rebalance_backtest(prices, target_weights, frequency="6D")
    returns_a = prices["A"].pct_change().fillna(0.0)
    pd.testing.assert_series_equal(result.gross_returns, returns_a, check_names=False)
