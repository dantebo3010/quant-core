from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.volatility import (
    atr,
    atr_norm,
    garman_klass_volatility,
    parkinson_volatility,
    rogers_satchell_volatility,
    true_range,
)


def test_true_range_hand_computed():
    high = pd.Series([10.0, 11.0, 12.0])
    low = pd.Series([9.0, 9.5, 10.5])
    close = pd.Series([9.5, 10.5, 11.5])
    tr = true_range(high, low, close)
    # day0: high-low=1 (no prev close)
    assert tr.iloc[0] == pytest.approx(1.0)
    # day1: max(11-9.5=1.5, |11-9.5|=1.5, |9.5-9.5|=0) = 1.5
    assert tr.iloc[1] == pytest.approx(1.5)


def test_atr_constant_series_is_zero(ohlc_factory):
    n = 30
    idx = pd.bdate_range("2024-01-02", periods=n)
    high = pd.Series([10.0] * n, index=idx)
    low = pd.Series([10.0] * n, index=idx)
    close = pd.Series([10.0] * n, index=idx)
    result = atr(high, low, close, window=14)
    valid = result.dropna()
    np.testing.assert_allclose(valid.to_numpy(), 0.0, atol=1e-12)


def test_atr_exactly_one_window_uses_wilder_mean_seed():
    high = pd.Series([2.0, 4.0, 5.0])
    low = pd.Series([0.0, 1.0, 3.0])
    close = pd.Series([1.0, 3.0, 4.0])
    result = atr(high, low, close, window=3)
    assert result.iloc[-1] == pytest.approx((2.0 + 3.0 + 2.0) / 3.0)


def test_atr_rejects_non_positive_window():
    values = pd.Series([1.0, 2.0])
    with pytest.raises(ValueError):
        atr(values, values, values, window=0)


def test_atr_norm_bounded_0_1(ohlc_factory):
    df = ohlc_factory(60, seed=1)
    result = atr_norm(df["high"], df["low"], df["close"], window=14).dropna()
    assert (result >= 0).all() and (result <= 1).all()


def test_parkinson_requires_periods_per_year_or_none(ohlc_factory):
    df = ohlc_factory(60, seed=1)
    unannualized = parkinson_volatility(df["high"], df["low"], periods_per_year=None)
    annualized = parkinson_volatility(df["high"], df["low"], periods_per_year=252)
    ratio = (annualized / unannualized).dropna()
    np.testing.assert_allclose(ratio.to_numpy(), np.sqrt(252), rtol=1e-10)


def test_parkinson_rejects_high_below_low():
    idx = pd.bdate_range("2024-01-02", periods=5)
    high = pd.Series([9.0] * 5, index=idx)
    low = pd.Series([10.0] * 5, index=idx)
    with pytest.raises(ValueError):
        parkinson_volatility(high, low, periods_per_year=252)


def test_garman_klass_and_rogers_satchell_nonnegative(ohlc_factory):
    df = ohlc_factory(60, seed=2)
    gk = garman_klass_volatility(
        df["open"], df["high"], df["low"], df["close"], periods_per_year=252
    ).dropna()
    rs = rogers_satchell_volatility(
        df["open"], df["high"], df["low"], df["close"], periods_per_year=252
    ).dropna()
    assert (gk >= 0).all()
    assert (rs >= 0).all()


def test_volatility_functions_do_not_mutate_input(ohlc_factory):
    df = ohlc_factory(60, seed=3)
    before = df.copy()
    atr(df["high"], df["low"], df["close"])
    parkinson_volatility(df["high"], df["low"], periods_per_year=252)
    garman_klass_volatility(df["open"], df["high"], df["low"], df["close"], periods_per_year=252)
    pd.testing.assert_frame_equal(df, before)
