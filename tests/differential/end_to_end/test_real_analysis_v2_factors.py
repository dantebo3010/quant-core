"""End-to-end differential tests: REAL, registered analysis_v2 FactorBase
subclasses driven through their actual production ``compute()`` path (via
``FactorRegistry``/``DataSourceContext``/``MockDataSource``), compared
against quant_core primitives fed the identical underlying data.

Every other differential test in this repo compares quant_core against
analysis_v2's *pure function* modules (``quant_lab``, ``expression/
functions.py``, ``core/utils.py``) -- genuine independent implementations,
but not necessarily the exact code path a real, registered factor calls.
This file goes one tier further: it imports the actual
``@FactorRegistry.register``-decorated class, runs its real ``compute()``
against a real (mock) data source exactly as analysis_v2's own pipeline
would, and only then reaches into the result to compare against
quant_core.

The 16-formula-category survey behind the specific classes chosen here is
recorded in the batch's CHANGELOG entry; it also names the near-misses
that were deliberately excluded (extra business logic layered on top of
the clean formula, e.g. ``liquidity_amihud_rank`` adding a cross-sectional
rank on top of the clean ``liquidity_amihud_ma20``) and the one formula
category with no registered consumer at all (Parabolic SAR).

Alignment strategy: rather than replicate each factor's own
``fetch_count``/``_trim_result``/warm-up arithmetic (every factor computes
these slightly differently, and several deliberately use a looser
``min_periods`` than quant_core's matching function -- documented per
case below), this over-fetches a generous superset window from the same
MockDataSource/symbol/end_date, computes the quant_core function over
that superset, and compares only at the index positions *both* sides
produced a non-null value. MockDataSource is verified deterministic per
symbol (see ``require_analysis_v2_mock_data_source``), so a larger
fetch's tail exactly reproduces a smaller fetch's values -- the
comparison is not sensitive to how much history either side used, and a
looser ``min_periods`` only ever adds a few extra leading rows that
neither a strict computation nor this comparison needs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.construction import amihud_illiquidity, reversal
from quant_core.factors.fundamental import (
    cumulative_to_quarterly,
    trailing_twelve_months,
    year_over_year,
)
from quant_core.indicators.channel import boll
from quant_core.indicators.moving import ema, ma
from quant_core.indicators.oscillator import kdj, macd, rsi
from quant_core.indicators.trend import bias, roc
from quant_core.indicators.ts_ops import ts_corr
from quant_core.indicators.volatility import atr
from tests.differential._oracles import (
    require_analysis_v2_dotted,
    require_analysis_v2_mock_data_source,
)

SYMBOLS = ["000001.SZ", "600000.SH"]
END_DATE = "2026-05-15"
SUPERSET_COUNT = 2000  # MockDataSource's own history floor caps this lower anyway
MIN_OVERLAP_FRACTION = 0.8  # most of history must be comparable, not just a handful of rows


def _assert_matches_on_overlap(ours: pd.Series, real: pd.Series, *, rtol: float = 1e-8) -> None:
    """Compare two series only where both have a non-null value.

    Real factors and quant_core sometimes use different min_periods
    conventions (a real factor's looser warm-up vs. quant_core's default
    strict one, or vice versa) -- deliberate, already-documented parameter
    choices, not something this end-to-end check is meant to re-litigate.
    What it must catch is a genuine formula mismatch, which shows up
    across the (large) region both sides *do* agree should have a value.
    """
    aligned = ours.reindex(real.index)
    mask = aligned.notna() & real.notna()
    overlap = int(mask.sum())
    assert overlap >= MIN_OVERLAP_FRACTION * real.notna().sum(), (
        f"only {overlap}/{real.notna().sum()} non-null positions overlap -- "
        "suspiciously little agreement on where a value should even exist"
    )
    np.testing.assert_allclose(
        aligned[mask].to_numpy(), real[mask].to_numpy(), rtol=rtol, equal_nan=False
    )


@pytest.fixture
def mock_ds():
    return require_analysis_v2_mock_data_source()


def _daily(mock_ds, symbol: str) -> pd.DataFrame:
    return mock_ds.get_stock_daily(symbol, end_date=END_DATE, count=SUPERSET_COUNT, adjust="qfq")


# analysis_v2/core/config.py::WARMUP_MARGIN, used by technical.py's own
# fetch_count = max(count + WARMUP_MARGIN, 250) at count=200.
TECHNICAL_FETCH_COUNT = max(200 + 50, 250)


def _daily_exact(mock_ds, symbol: str, count: int) -> pd.DataFrame:
    """Fetch the *exact* window a real factor's own compute() used,
    rather than a generous superset. Required for any function built on
    .ewm() recursion (ema/macd/atr/kdj): unlike a plain rolling window,
    an EMA's value at a given date technically depends (with
    exponentially decaying but never-zero weight) on every bar before it,
    so seeding the recursion from a different starting point than the
    real factor used produces a small but real numerical difference --
    not a formula bug, just two correctly-computed EMAs with different
    histories behind them. Fetching the identical window sidesteps the
    question entirely rather than papering over it with a looser
    tolerance.
    """
    return mock_ds.get_stock_daily(symbol, end_date=END_DATE, count=count, adjust="qfq")


# --- momentum / reversal ---------------------------------------------------


def test_reversal_5y_matches_real_factor(mock_ds):
    """analysis_v2.factors.momentum.Reversal5YTrueFactor:
    -close.pct_change(504) -- a direct, unmodified match for
    quant_core.factors.construction.reversal(close, window=504)."""
    mod = require_analysis_v2_dotted("analysis_v2.factors.momentum")
    factor = mod.Reversal5YTrueFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        assert not real_result.empty
        ours = reversal(_daily(mock_ds, symbol)["close"], window=504)
        _assert_matches_on_overlap(ours, real_result)
        assert real_result.notna().sum() > 50


# --- technical.py: plain indicator wrappers, real registered factors ------


@pytest.mark.parametrize(
    ("factor_name", "window"),
    [("MA5Factor", 5), ("MA20Factor", 20), ("MA60Factor", 60)],
)
def test_ma_factors_match_real_factor(mock_ds, factor_name, window):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = getattr(mod, factor_name)()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        ours = ma(_daily(mock_ds, symbol)["close"], window=window)
        _assert_matches_on_overlap(ours, real_result)


@pytest.mark.parametrize(("factor_name", "span"), [("EMA12Factor", 12), ("EMA26Factor", 26)])
def test_ema_factors_match_real_factor(mock_ds, factor_name, span):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = getattr(mod, factor_name)()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        close = _daily_exact(mock_ds, symbol, TECHNICAL_FETCH_COUNT)["close"]
        ours = ema(close, span=span)
        _assert_matches_on_overlap(ours, real_result)


@pytest.mark.parametrize(("factor_name", "window"), [("RSI6Factor", 6), ("RSI14Factor", 14)])
def test_rsi_factors_match_real_factor(mock_ds, factor_name, window):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = getattr(mod, factor_name)()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        ours = rsi(_daily(mock_ds, symbol)["close"], window=window)
        _assert_matches_on_overlap(ours, real_result)


def test_macd_factor_matches_real_factor(mock_ds):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = mod.MACDFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        close = _daily_exact(mock_ds, symbol, TECHNICAL_FETCH_COUNT)["close"]
        dif, dea, hist = macd(close)
        _assert_matches_on_overlap(dif, real_result["macd_dif"])
        _assert_matches_on_overlap(dea, real_result["macd_dea"])
        _assert_matches_on_overlap(hist, real_result["macd_hist"])


def test_atr14_factor_matches_real_factor(mock_ds):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = mod.ATR14Factor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        df = _daily_exact(mock_ds, symbol, TECHNICAL_FETCH_COUNT)
        ours = atr(df["high"], df["low"], df["close"], window=14)
        _assert_matches_on_overlap(ours, real_result)


def test_boll_factor_matches_real_factor(mock_ds):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = mod.BollFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        close = _daily(mock_ds, symbol)["close"]
        upper, mid, lower = boll(close, window=20, num_std=2.0)
        _assert_matches_on_overlap(upper, real_result["boll_upper"])
        _assert_matches_on_overlap(mid, real_result["boll_mid"])
        _assert_matches_on_overlap(lower, real_result["boll_lower"])


def test_kdj_factor_matches_real_factor(mock_ds):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = mod.KDJFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        df = _daily_exact(mock_ds, symbol, TECHNICAL_FETCH_COUNT)
        k, d, j = kdj(df["high"], df["low"], df["close"])
        _assert_matches_on_overlap(k, real_result["kdj_k"])
        _assert_matches_on_overlap(d, real_result["kdj_d"])
        _assert_matches_on_overlap(j, real_result["kdj_j"])


def test_roc6_factor_matches_real_factor(mock_ds):
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = mod.ROC6Factor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        ours = roc(_daily(mock_ds, symbol)["close"], window=6)
        _assert_matches_on_overlap(ours, real_result)


def test_bias5_factor_matches_real_factor(mock_ds):
    """BIAS5Factor computes safe_divide(close - ma5, ma5) * 100 by hand
    (near-zero-threshold division guard) rather than calling a dedicated
    bias() helper; quant_core.indicators.trend.bias uses an exact-zero
    .replace() guard instead -- the same documented divergence class as
    momentum's zero-price handling. Real (non-degenerate) MA values never
    land in that gap, so this is still a meaningful formula check."""
    mod = require_analysis_v2_dotted("analysis_v2.factors.technical")
    factor = mod.BIAS5Factor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        ours = bias(_daily(mock_ds, symbol)["close"], window=5)
        _assert_matches_on_overlap(ours, real_result)


# --- amihud illiquidity (composed real factor, two registered classes) ----


def test_amihud_illiquidity_matches_real_factor(mock_ds):
    """LiquidityAmihudMa20Factor composes two registered factors:
    LiquidityAmihudExtFactor (|ret|/amount, no scale) then a plain
    rolling(20, min_periods=5).mean() on top -- textbook Amihud, but with
    two deliberate parameter differences from
    quant_core.factors.construction.amihud_illiquidity: no 1e9 scale
    (quant_lab's convention, which amihud_illiquidity matches, uses 1e9
    for a convenient CNY range) and a looser min_periods. Neither changes
    the *value* at any row where a full 20-bar window is available (scale
    factors out of a mean; min_periods only decides whether a partial
    window gets a value at all) -- so this compares real_result * 1e9
    against ours on their full-window overlap.

    One more real-factor quirk this surfaced and must account for:
    LiquidityAmihudMa20Factor.compute() passes its own ``count`` down into
    LiquidityAmihudExtFactor.compute(..., count=count) *before* taking the
    rolling mean -- so the daily |ret|/amount leg is trimmed to `count`
    rows first, and the rolling(20, min_periods=5) then runs over that
    already-trimmed series. For the leading window-min_periods=15 rows of
    the trimmed output, that rolling window is edge-truncated by the trim
    boundary rather than reaching into fuller history the way a
    full-history computation (this test's ``ours``) does -- a real
    artifact of the composed factor's own implementation, not a
    quant_core question, so those 15 rows are excluded here.
    """
    mod = require_analysis_v2_dotted("analysis_v2.factors.defense_liquidity_ext")
    factor = mod.LiquidityAmihudMa20Factor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        real_result = real_result[real_result.notna()].iloc[15:]
        df = _daily(mock_ds, symbol)
        returns = df["close"].pct_change()
        ours = amihud_illiquidity(returns, df["amount"], window=20)
        _assert_matches_on_overlap(ours, real_result * 1e9)


# --- rolling correlation ---------------------------------------------------


def test_cpv_pv_corr_matches_real_factor(mock_ds):
    """CPVPVCorrFactor's compute() body (not its docstring's cross-
    sectional description) is a plain close-vs-volume rolling correlation:
    close.rolling(20, min_periods=10).corr(volume). quant_core's ts_corr
    uses min_periods=1 -- again only affects partial-window rows."""
    mod = require_analysis_v2_dotted("analysis_v2.factors.jk2bt")
    factor = mod.CPVPVCorrFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE, count=200)
        df = _daily(mock_ds, symbol)
        ours = ts_corr(df["close"], df["volume"], window=20)
        _assert_matches_on_overlap(ours, real_result)


# --- financial: TTM and YoY, real registered factors -----------------------


def _is_q1(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(index.month == 3, index=index)


def test_total_operating_revenue_ttm_matches_real_factor(mock_ds):
    """TotalOperatingRevenueTTMFactor delegates to
    analysis_v2/core/utils.py::calc_ttm (via financials/_utils.py::_ttm),
    which is itself the de-cumulate-then-sum-last-4 pipeline this batch
    split into cumulative_to_quarterly + trailing_twelve_months. calc_ttm
    infers "Q1" from index.month == 3; MockDataSource's report dates are
    always exactly month 3/6/9/12 (business-day-adjusted but never across
    a month boundary), so that mask is reproduced directly here rather
    than guessed at."""
    mod = require_analysis_v2_dotted("analysis_v2.factors.financials.profitability")
    factor = mod.TotalOperatingRevenueTTMFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE)
        assert not real_result.empty

        income = mock_ds.get_financial(symbol, table="income", period="quarterly")
        revenue = (
            income["total_revenue"] if "total_revenue" in income else income["operating_revenue"]
        )
        quarterly = cumulative_to_quarterly(revenue, is_period_start=_is_q1(revenue.index))
        ours = trailing_twelve_months(quarterly)

        _assert_matches_on_overlap(ours, real_result)


def test_inc_revenue_yoy_matches_real_factor(mock_ds):
    """IncRevenueYOYFactor: _calc_yoy_growth(revenue) * 100, where
    _calc_yoy_growth is (x - x.shift(4)) / abs(x.shift(4)) -- exactly
    quant_core.factors.fundamental.year_over_year(x, periods_per_year=4).
    Note revenue here is still the *cumulative* within-fiscal-year figure
    (this factor does not de-cumulate first) -- year_over_year is agnostic
    to that, it only needs a same-frequency series and a period count."""
    mod = require_analysis_v2_dotted("analysis_v2.factors.financials.growth")
    factor = mod.IncRevenueYOYFactor()
    for symbol in SYMBOLS:
        real_result = factor.compute(symbol, end_date=END_DATE)
        assert not real_result.empty

        income = mock_ds.get_financial(symbol, table="income", period="quarterly")
        revenue = income["operating_revenue"]
        ours = year_over_year(revenue, periods_per_year=4) * 100

        _assert_matches_on_overlap(ours, real_result)
