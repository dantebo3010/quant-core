from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.exceptions import AlignmentError
from quant_core.factors.construction import (
    amihud_illiquidity,
    momentum,
    realized_volatility,
    reversal,
    value_ratio,
)


def test_momentum_hand_computed():
    close = pd.Series([100.0, 110.0, 121.0, 133.1])
    result = momentum(close, window=1)
    # (110-100)/100, (121-110)/110, (133.1-121)/121
    np.testing.assert_allclose(result.dropna().to_numpy(), [0.1, 0.1, 0.1], rtol=1e-10)


def test_momentum_matches_pct_change_at_skip_zero():
    close = pd.Series([100.0, 105.0, 98.0, 120.0, 130.0])
    result = momentum(close, window=2, skip=0)
    expected = close.pct_change(2)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_momentum_skip_shifts_the_window():
    close = pd.Series([100.0, 110.0, 121.0, 133.1, 146.41])
    # window=1, skip=1: return from 2 bars ago to 1 bar ago, ignoring the
    # most recent bar entirely.
    result = momentum(close, window=1, skip=1)
    expected = pd.Series([np.nan, np.nan, 0.1, 0.1, 0.1])
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_momentum_zero_price_window_ago_is_nan_not_inf():
    close = pd.Series([0.0, 5.0, 10.0])
    result = momentum(close, window=1)
    assert pd.isna(result.iloc[1])
    assert not np.isinf(result.iloc[1])


def test_momentum_rejects_bad_window_and_skip():
    close = pd.Series([1.0, 2.0])
    with pytest.raises(ValueError):
        momentum(close, window=0)
    with pytest.raises(ValueError):
        momentum(close, window=1, skip=-1)


def test_reversal_is_negative_momentum():
    close = pd.Series([100.0, 90.0, 99.0, 80.0])
    np.testing.assert_allclose(
        reversal(close, window=1).to_numpy(),
        (-momentum(close, window=1)).to_numpy(),
        equal_nan=True,
    )


def test_realized_volatility_constant_returns_is_zero():
    returns = pd.Series([0.01] * 10)
    result = realized_volatility(returns, window=5, ddof=1, periods_per_year=None)
    np.testing.assert_allclose(result.dropna().to_numpy(), 0.0, atol=1e-12)


def test_realized_volatility_annualizes():
    returns = pd.Series([0.01, -0.02, 0.015, -0.005, 0.02, 0.01, -0.01, 0.03])
    unannualized = realized_volatility(returns, window=4, ddof=1, periods_per_year=None)
    annualized = realized_volatility(returns, window=4, ddof=1, periods_per_year=252)
    np.testing.assert_allclose(
        annualized.dropna().to_numpy(),
        (unannualized * np.sqrt(252)).dropna().to_numpy(),
        rtol=1e-10,
    )


def test_realized_volatility_strict_warmup():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03])
    result = realized_volatility(returns, window=4, ddof=1, periods_per_year=None)
    assert result.iloc[:3].isna().all()
    assert pd.notna(result.iloc[3])


def test_amihud_illiquidity_hand_computed():
    returns = pd.Series([0.1, -0.2, 0.05])
    turnover_value = pd.Series([1e9, 2e9, 5e8])
    result = amihud_illiquidity(returns, turnover_value, window=1)
    expected = (returns.abs() / turnover_value * 1e9).rolling(1).mean()
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_amihud_illiquidity_zero_turnover_is_nan():
    returns = pd.Series([0.1, 0.2])
    turnover_value = pd.Series([0.0, 1e9])
    result = amihud_illiquidity(returns, turnover_value, window=1)
    assert pd.isna(result.iloc[0])
    assert pd.notna(result.iloc[1])


def test_amihud_illiquidity_rejects_misaligned_inputs():
    returns = pd.Series([0.1, 0.2], index=[0, 1])
    turnover_value = pd.Series([1e9, 2e9], index=[1, 2])
    with pytest.raises(AlignmentError):
        amihud_illiquidity(returns, turnover_value, window=1)


def test_value_ratio_nan_policy_default():
    numerator = pd.Series([1.0, 2.0, 3.0])
    denominator = pd.Series([2.0, 0.0, -1.0])
    result = value_ratio(numerator, denominator)
    np.testing.assert_allclose(result.to_numpy(), [0.5, np.nan, -3.0], equal_nan=True)


def test_value_ratio_zero_policy():
    numerator = pd.Series([1.0, 2.0])
    denominator = pd.Series([2.0, 0.0])
    result = value_ratio(numerator, denominator, zero_denominator="zero")
    np.testing.assert_allclose(result.to_numpy(), [0.5, 0.0])


def test_value_ratio_raise_policy():
    numerator = pd.Series([1.0, 2.0])
    denominator = pd.Series([2.0, 0.0])
    with pytest.raises(ValueError):
        value_ratio(numerator, denominator, zero_denominator="raise")


def test_value_ratio_raise_policy_passes_when_no_zero():
    numerator = pd.Series([1.0, 2.0])
    denominator = pd.Series([2.0, 4.0])
    result = value_ratio(numerator, denominator, zero_denominator="raise")
    np.testing.assert_allclose(result.to_numpy(), [0.5, 0.5])


def test_construction_functions_do_not_mutate_input(ohlc_factory):
    df = ohlc_factory(40, seed=1)
    close_before = df["close"].copy()
    volume_before = df["volume"].copy()
    returns = df["close"].pct_change()
    returns_before = returns.copy()

    momentum(df["close"], window=5)
    reversal(df["close"], window=5)
    realized_volatility(returns, window=5, ddof=1, periods_per_year=None)
    amihud_illiquidity(returns, df["volume"], window=5)
    value_ratio(df["close"], df["volume"])

    pd.testing.assert_series_equal(df["close"], close_before)
    pd.testing.assert_series_equal(df["volume"], volume_before)
    pd.testing.assert_series_equal(returns, returns_before)
