"""Differential tests against analysis_v2/analysis_v2/indicators/indicators.py.

Requires ANALYSIS_V2_PATH to point at a checkout containing the
`analysis_v2` package; skipped otherwise. This is the second oracle
referenced in docs/migration/technical-spec.md section 5.2 (the first,
TA-Lib, is not installed in this environment and its tests skip too).
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.indicators.candle import body_ratio
from quant_core.indicators.channel import boll, highest, lowest, percentile_rank
from quant_core.indicators.moving import ema, kama, ma, wma
from quant_core.indicators.oscillator import cci, kdj, macd, rsi, wr
from quant_core.indicators.trend import adx, bias, momentum, roc, sar
from quant_core.indicators.volatility import atr
from quant_core.indicators.volume import cmf, mfi, obv, vwma
from tests.differential._oracles import require_analysis_v2


@pytest.fixture
def legacy():
    require_analysis_v2()
    import importlib

    return importlib.import_module("analysis_v2.indicators.indicators")


def test_ma(legacy, series_factory):
    s = series_factory(80, seed=1)
    np.testing.assert_allclose(
        ma(s, window=10).to_numpy(), legacy.ma(s, 10).to_numpy(), equal_nan=True
    )


def test_ema(legacy, series_factory):
    s = series_factory(80, seed=1)
    np.testing.assert_allclose(
        ema(s, span=10).to_numpy(), legacy.ema(s, 10).to_numpy(), equal_nan=True
    )


def test_wma(legacy, series_factory):
    s = series_factory(80, seed=1)
    np.testing.assert_allclose(
        wma(s, window=10).to_numpy(), legacy.wma(s, 10).to_numpy(), equal_nan=True
    )


def test_kama(legacy, series_factory):
    s = series_factory(80, seed=1)
    np.testing.assert_allclose(
        kama(s, window=10).to_numpy(), legacy.kama(s, 10).to_numpy(), equal_nan=True
    )


def test_rsi(legacy, series_factory):
    s = series_factory(80, seed=2)
    np.testing.assert_allclose(
        rsi(s, window=14).to_numpy(), legacy.rsi(s, 14).to_numpy(), equal_nan=True
    )


def test_macd(legacy, series_factory):
    s = series_factory(80, seed=2)
    dif, dea, hist = macd(s)
    ldif, ldea, lhist = legacy.macd(s)
    np.testing.assert_allclose(dif.to_numpy(), ldif.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(dea.to_numpy(), ldea.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(hist.to_numpy(), lhist.to_numpy(), equal_nan=True)


def test_kdj(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=3)
    k, d, j = kdj(df["high"], df["low"], df["close"])
    lk, ld, lj = legacy.kdj(df["high"], df["low"], df["close"])
    np.testing.assert_allclose(k.to_numpy(), lk.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(d.to_numpy(), ld.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(j.to_numpy(), lj.to_numpy(), equal_nan=True)


def test_wr(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=3)
    np.testing.assert_allclose(
        wr(df["high"], df["low"], df["close"]).to_numpy(),
        legacy.wr(df["high"], df["low"], df["close"]).to_numpy(),
        equal_nan=True,
    )


def test_cci(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=3)
    np.testing.assert_allclose(
        cci(df["high"], df["low"], df["close"]).to_numpy(),
        legacy.cci(df["high"], df["low"], df["close"]).to_numpy(),
        equal_nan=True,
        rtol=1e-8,
    )


def test_atr(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=4)
    np.testing.assert_allclose(
        atr(df["high"], df["low"], df["close"]).to_numpy(),
        legacy.atr(df["high"], df["low"], df["close"]).to_numpy(),
        equal_nan=True,
    )


def test_obv(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=5)
    np.testing.assert_allclose(
        obv(df["close"], df["volume"]).to_numpy(),
        legacy.obv(df["close"], df["volume"]).to_numpy(),
        equal_nan=True,
    )


def test_vwma(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=5)
    np.testing.assert_allclose(
        vwma(df["close"], df["volume"]).to_numpy(),
        legacy.vwma(df["close"], df["volume"]).to_numpy(),
        equal_nan=True,
    )


def test_mfi(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=5)
    np.testing.assert_allclose(
        mfi(df["high"], df["low"], df["close"], df["volume"]).to_numpy(),
        legacy.mfi(df["high"], df["low"], df["close"], df["volume"]).to_numpy(),
        equal_nan=True,
    )


def test_cmf(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=5)
    np.testing.assert_allclose(
        cmf(df["high"], df["low"], df["close"], df["volume"]).to_numpy(),
        legacy.cmf(df["high"], df["low"], df["close"], df["volume"]).to_numpy(),
        equal_nan=True,
    )


def test_highest_lowest(legacy, series_factory):
    s = series_factory(80, seed=6)
    np.testing.assert_allclose(
        highest(s, window=10).to_numpy(), legacy.highest(s, 10).to_numpy(), equal_nan=True
    )
    np.testing.assert_allclose(
        lowest(s, window=10).to_numpy(), legacy.lowest(s, 10).to_numpy(), equal_nan=True
    )


def test_boll(legacy, series_factory):
    s = series_factory(80, seed=6)
    upper, mid, lower = boll(s, window=20)
    lu, lm, ll = legacy.boll(s, 20)
    np.testing.assert_allclose(upper.to_numpy(), lu.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(mid.to_numpy(), lm.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(lower.to_numpy(), ll.to_numpy(), equal_nan=True)


def test_percentile_rank(legacy, series_factory):
    s = series_factory(80, seed=6)
    np.testing.assert_allclose(
        percentile_rank(s, window=20).to_numpy(),
        legacy.percentile_rank(s, 20).to_numpy(),
        equal_nan=True,
    )


def test_bias(legacy, series_factory):
    s = series_factory(80, seed=7)
    np.testing.assert_allclose(
        bias(s, window=10).to_numpy(), legacy.bias(s, 10).to_numpy(), equal_nan=True
    )


def test_roc(legacy, series_factory):
    s = series_factory(80, seed=7)
    np.testing.assert_allclose(
        roc(s, window=12).to_numpy(), legacy.roc(s, 12).to_numpy(), equal_nan=True
    )


def test_momentum(legacy, series_factory):
    s = series_factory(80, seed=7)
    np.testing.assert_allclose(
        momentum(s, window=10).to_numpy(), legacy.momentum(s, 10).to_numpy(), equal_nan=True
    )


def test_sar(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=8)
    np.testing.assert_allclose(
        sar(df["high"], df["low"]).to_numpy(),
        legacy.sar(df["high"], df["low"]).to_numpy(),
        equal_nan=True,
    )


def test_adx(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=8)
    adx_val, plus_di, minus_di = adx(df["high"], df["low"], df["close"], window=14)
    ladx, lplus, lminus = legacy.adx(df["high"], df["low"], df["close"], 14)
    np.testing.assert_allclose(adx_val.to_numpy(), ladx.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(plus_di.to_numpy(), lplus.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(minus_di.to_numpy(), lminus.to_numpy(), equal_nan=True)


def test_body_ratio(legacy, ohlc_factory):
    df = ohlc_factory(80, seed=9)
    np.testing.assert_allclose(
        body_ratio(df["open"], df["high"], df["low"], df["close"]).to_numpy(),
        legacy.body_ratio(df["open"], df["high"], df["low"], df["close"]).to_numpy(),
        equal_nan=True,
    )
