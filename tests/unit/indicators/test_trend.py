from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.trend import adx, bias, dmi, ma_multi_align, momentum, roc, sar


def test_bias_zero_when_close_equals_ma():
    s = pd.Series([10.0] * 20)
    result = bias(s, window=5).dropna()
    np.testing.assert_allclose(result.to_numpy(), 0.0, atol=1e-10)


def test_roc_hand_computed():
    s = pd.Series([100.0, 110.0, 121.0])
    result = roc(s, window=1)
    assert result.iloc[1] == pytest.approx(10.0)
    assert result.iloc[2] == pytest.approx(10.0)


def test_roc_zero_base_is_nan():
    s = pd.Series([0.0, 5.0, 10.0])
    result = roc(s, window=1)
    assert pd.isna(result.iloc[1])


def test_momentum_hand_computed():
    s = pd.Series([1.0, 2.0, 4.0, 8.0])
    result = momentum(s, window=1)
    np.testing.assert_allclose(result.dropna().to_numpy(), [1.0, 2.0, 4.0])


def test_sar_empty_series():
    s = pd.Series([], dtype=float)
    result = sar(s, s)
    assert len(result) == 0


def test_sar_length_matches_input(ohlc_factory):
    df = ohlc_factory(40, seed=1)
    result = sar(df["high"], df["low"])
    assert len(result) == len(df)


def test_adx_returns_three_series_same_length(ohlc_factory):
    df = ohlc_factory(60, seed=2)
    adx_val, plus_di, minus_di = adx(df["high"], df["low"], df["close"], window=14)
    assert len(adx_val) == len(plus_di) == len(minus_di) == len(df)


def test_dmi_matches_adx_di_components(ohlc_factory):
    df = ohlc_factory(60, seed=2)
    _, plus_di_a, minus_di_a = adx(df["high"], df["low"], df["close"], window=14)
    plus_di_b, minus_di_b = dmi(df["high"], df["low"], df["close"], window=14)
    pd.testing.assert_series_equal(plus_di_a, plus_di_b)
    pd.testing.assert_series_equal(minus_di_a, minus_di_b)


def test_ma_multi_align_perfect_uptrend_is_one():
    s = pd.Series(np.arange(1, 101, dtype=float))
    result = ma_multi_align(s, windows=(5, 10, 20))
    assert result.iloc[-1] == pytest.approx(1.0)


def test_ma_multi_align_flat_series_is_zero():
    s = pd.Series([10.0] * 100)
    result = ma_multi_align(s, windows=(5, 10, 20))
    assert result.iloc[-1] == pytest.approx(0.0)


def test_trend_functions_do_not_mutate_input(ohlc_factory):
    df = ohlc_factory(60, seed=3)
    before = df.copy()
    adx(df["high"], df["low"], df["close"])
    sar(df["high"], df["low"])
    bias(df["close"], window=5)
    pd.testing.assert_frame_equal(df, before)
