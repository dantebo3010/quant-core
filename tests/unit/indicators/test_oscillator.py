from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.oscillator import cci, kdj, macd, rsi, wr


def test_rsi_bounded_0_100(series_factory):
    s = series_factory(200, seed=3)
    r = rsi(s, window=14).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_rsi_flat_series_is_nan():
    s = pd.Series([10.0] * 20)
    r = rsi(s, window=14)
    assert r.dropna().isna().all() or r.dropna().empty


def test_rsi_strictly_increasing_is_100():
    s = pd.Series(np.arange(1, 21, dtype=float))
    r = rsi(s, window=14)
    assert r.dropna().iloc[-1] == pytest.approx(100.0)


def test_macd_short_series_returns_all_nan():
    s = pd.Series([1.0, 2.0, 3.0])
    dif, dea, hist = macd(s, fast=12, slow=26, signal=9)
    assert dif.isna().all() and dea.isna().all() and hist.isna().all()


def test_macd_histogram_equals_twice_dif_minus_dea(series_factory):
    s = series_factory(100, seed=4)
    dif, dea, hist = macd(s)
    valid = hist.dropna().index
    np.testing.assert_allclose(
        hist.loc[valid].to_numpy(), ((dif - dea) * 2).loc[valid].to_numpy()
    )


def test_kdj_j_equals_3k_minus_2d(ohlc_factory):
    df = ohlc_factory(60, seed=5)
    k, d, j = kdj(df["high"], df["low"], df["close"])
    np.testing.assert_allclose((3 * k - 2 * d).to_numpy(), j.to_numpy())


def test_wr_bounded_neg100_0(ohlc_factory):
    df = ohlc_factory(60, seed=5)
    w = wr(df["high"], df["low"], df["close"]).dropna()
    assert (w >= -100).all() and (w <= 0).all()


def test_wr_flat_high_low_is_nan():
    close = pd.Series([10.0] * 20)
    w = wr(close, close, close)
    assert w.dropna().empty


def test_cci_constant_series_is_nan():
    close = pd.Series([10.0] * 30)
    result = cci(close, close, close, window=14)
    assert result.dropna().empty


def test_oscillators_do_not_mutate_input(ohlc_factory):
    df = ohlc_factory(60, seed=5)
    high, low, close = df["high"], df["low"], df["close"]
    h0, l0, c0 = high.copy(), low.copy(), close.copy()
    rsi(close)
    macd(close)
    kdj(high, low, close)
    wr(high, low, close)
    cci(high, low, close)
    pd.testing.assert_series_equal(high, h0)
    pd.testing.assert_series_equal(low, l0)
    pd.testing.assert_series_equal(close, c0)
