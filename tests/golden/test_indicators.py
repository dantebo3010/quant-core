"""Golden anchors for quant_core.indicators. See docs/versioning.md section 5."""

from __future__ import annotations

from quant_core.indicators.candle import body_ratio
from quant_core.indicators.channel import boll, highest, percentile_rank
from quant_core.indicators.moving import ema, kama, ma, wma
from quant_core.indicators.oscillator import cci, kdj, macd, rsi, wr
from quant_core.indicators.trend import adx, bias, roc, sar
from quant_core.indicators.volatility import atr, garman_klass_volatility, parkinson_volatility
from quant_core.indicators.volume import cmf, mfi, obv, vwma
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_ma(series_factory):
    s = series_factory(60, seed=101)
    assert_golden("indicators.ma", {"seed": 101}, ma(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_ema(series_factory):
    s = series_factory(60, seed=101)
    assert_golden("indicators.ema", {"seed": 101}, ema(s, span=10), rtol=RTOL, atol=ATOL)


def test_golden_wma(series_factory):
    s = series_factory(60, seed=101)
    assert_golden("indicators.wma", {"seed": 101}, wma(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_kama(series_factory):
    s = series_factory(60, seed=101)
    assert_golden("indicators.kama", {"seed": 101}, kama(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_rsi(series_factory):
    s = series_factory(60, seed=102)
    assert_golden("indicators.rsi", {"seed": 102}, rsi(s, window=14), rtol=RTOL, atol=ATOL)


def test_golden_macd(series_factory):
    s = series_factory(60, seed=102)
    dif, dea, hist = macd(s)
    assert_golden("indicators.macd_dif", {"seed": 102}, dif, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.macd_dea", {"seed": 102}, dea, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.macd_hist", {"seed": 102}, hist, rtol=RTOL, atol=ATOL)


def test_golden_kdj(ohlc_factory):
    df = ohlc_factory(60, seed=103)
    k, d, j = kdj(df["high"], df["low"], df["close"])
    assert_golden("indicators.kdj_k", {"seed": 103}, k, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.kdj_d", {"seed": 103}, d, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.kdj_j", {"seed": 103}, j, rtol=RTOL, atol=ATOL)


def test_golden_wr(ohlc_factory):
    df = ohlc_factory(60, seed=103)
    assert_golden(
        "indicators.wr", {"seed": 103}, wr(df["high"], df["low"], df["close"]), rtol=RTOL, atol=ATOL
    )


def test_golden_cci(ohlc_factory):
    df = ohlc_factory(60, seed=103)
    assert_golden(
        "indicators.cci",
        {"seed": 103},
        cci(df["high"], df["low"], df["close"]),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_atr(ohlc_factory):
    df = ohlc_factory(60, seed=104)
    assert_golden(
        "indicators.atr", {"seed": 104}, atr(df["high"], df["low"], df["close"]), rtol=RTOL, atol=ATOL
    )


def test_golden_parkinson(ohlc_factory):
    df = ohlc_factory(60, seed=104)
    assert_golden(
        "indicators.parkinson",
        {"seed": 104},
        parkinson_volatility(df["high"], df["low"], periods_per_year=252),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_garman_klass(ohlc_factory):
    df = ohlc_factory(60, seed=104)
    assert_golden(
        "indicators.garman_klass",
        {"seed": 104},
        garman_klass_volatility(df["open"], df["high"], df["low"], df["close"], periods_per_year=252),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_obv(ohlc_factory):
    df = ohlc_factory(60, seed=105)
    assert_golden("indicators.obv", {"seed": 105}, obv(df["close"], df["volume"]), rtol=RTOL, atol=ATOL)


def test_golden_vwma(ohlc_factory):
    df = ohlc_factory(60, seed=105)
    assert_golden(
        "indicators.vwma", {"seed": 105}, vwma(df["close"], df["volume"]), rtol=RTOL, atol=ATOL
    )


def test_golden_mfi(ohlc_factory):
    df = ohlc_factory(60, seed=105)
    assert_golden(
        "indicators.mfi",
        {"seed": 105},
        mfi(df["high"], df["low"], df["close"], df["volume"]),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_cmf(ohlc_factory):
    df = ohlc_factory(60, seed=105)
    assert_golden(
        "indicators.cmf",
        {"seed": 105},
        cmf(df["high"], df["low"], df["close"], df["volume"]),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_boll(series_factory):
    s = series_factory(60, seed=106)
    upper, mid, lower = boll(s, window=20)
    assert_golden("indicators.boll_upper", {"seed": 106}, upper, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.boll_mid", {"seed": 106}, mid, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.boll_lower", {"seed": 106}, lower, rtol=RTOL, atol=ATOL)


def test_golden_highest(series_factory):
    s = series_factory(60, seed=106)
    assert_golden("indicators.highest", {"seed": 106}, highest(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_percentile_rank(series_factory):
    s = series_factory(60, seed=106)
    assert_golden(
        "indicators.percentile_rank", {"seed": 106}, percentile_rank(s, window=20), rtol=RTOL, atol=ATOL
    )


def test_golden_bias(series_factory):
    s = series_factory(60, seed=107)
    assert_golden("indicators.bias", {"seed": 107}, bias(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_roc(series_factory):
    s = series_factory(60, seed=107)
    assert_golden("indicators.roc", {"seed": 107}, roc(s, window=12), rtol=RTOL, atol=ATOL)


def test_golden_sar(ohlc_factory):
    df = ohlc_factory(60, seed=108)
    assert_golden("indicators.sar", {"seed": 108}, sar(df["high"], df["low"]), rtol=RTOL, atol=ATOL)


def test_golden_adx(ohlc_factory):
    df = ohlc_factory(60, seed=108)
    adx_val, plus_di, minus_di = adx(df["high"], df["low"], df["close"], window=14)
    assert_golden("indicators.adx", {"seed": 108}, adx_val, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.adx_plus_di", {"seed": 108}, plus_di, rtol=RTOL, atol=ATOL)
    assert_golden("indicators.adx_minus_di", {"seed": 108}, minus_di, rtol=RTOL, atol=ATOL)


def test_golden_body_ratio(ohlc_factory):
    df = ohlc_factory(60, seed=109)
    assert_golden(
        "indicators.body_ratio",
        {"seed": 109},
        body_ratio(df["open"], df["high"], df["low"], df["close"]),
        rtol=RTOL,
        atol=ATOL,
    )
