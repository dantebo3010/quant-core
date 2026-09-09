"""Golden anchors for quant_core.factors."""

from __future__ import annotations

from quant_core.factors.combine import combine_factors, vec_avg, vec_max, vec_min, vec_sum
from quant_core.factors.construction import (
    amihud_illiquidity,
    momentum,
    realized_volatility,
    reversal,
    value_ratio,
)
from quant_core.factors.cross_section import (
    cross_rank,
    cross_zscore,
    demean,
    quantile_bucket,
    winsorize,
)
from quant_core.factors.neutralize import neutralize
from quant_core.factors.transforms import decay_linear, quantile, ts_av_diff, ts_product
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_cross_rank(panel_factory):
    panel = panel_factory(20, 12, seed=201, holes=True)
    assert_golden("factors.cross_rank", {"seed": 201}, cross_rank(panel), rtol=RTOL, atol=ATOL)


def test_golden_cross_zscore(panel_factory):
    panel = panel_factory(20, 12, seed=201, holes=True)
    assert_golden("factors.cross_zscore", {"seed": 201}, cross_zscore(panel), rtol=RTOL, atol=ATOL)


def test_golden_winsorize_quantile(panel_factory):
    panel = panel_factory(20, 12, seed=202)
    result = winsorize(panel, method="quantile", limits=(0.05, 0.05))
    assert_golden("factors.winsorize_quantile", {"seed": 202}, result, rtol=RTOL, atol=ATOL)


def test_golden_winsorize_mad(panel_factory):
    panel = panel_factory(20, 12, seed=202)
    result = winsorize(panel, method="mad", mad_n=3.0)
    assert_golden("factors.winsorize_mad", {"seed": 202}, result, rtol=RTOL, atol=ATOL)


def test_golden_demean(panel_factory):
    panel = panel_factory(20, 12, seed=203)
    industry = __import__("pandas").Series(
        {c: ("g1" if i % 2 == 0 else "g2") for i, c in enumerate(panel.columns)}
    )
    assert_golden("factors.demean", {"seed": 203}, demean(panel, by=industry), rtol=RTOL, atol=ATOL)


def test_golden_quantile_bucket(panel_factory):
    panel = panel_factory(20, 12, seed=204)
    assert_golden(
        "factors.quantile_bucket",
        {"seed": 204},
        quantile_bucket(panel, n_buckets=4),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_neutralize(panel_factory):
    panel = panel_factory(20, 15, seed=205)
    industry = __import__("pandas").Series(
        {c: ("g1" if i % 3 == 0 else "g2") for i, c in enumerate(panel.columns)}
    )
    result = neutralize(panel, industry=industry, min_group_size=10)
    assert_golden("factors.neutralize", {"seed": 205}, result, rtol=RTOL, atol=ATOL)


def test_golden_momentum(panel_ohlc_factory):
    close = panel_ohlc_factory(40, 6, seed=206)["close"]
    result = momentum(close, window=10, skip=2)
    assert_golden("factors.momentum", {"seed": 206}, result, rtol=RTOL, atol=ATOL)


def test_golden_reversal(panel_ohlc_factory):
    close = panel_ohlc_factory(40, 6, seed=206)["close"]
    result = reversal(close, window=10)
    assert_golden("factors.reversal", {"seed": 206}, result, rtol=RTOL, atol=ATOL)


def test_golden_realized_volatility(panel_ohlc_factory):
    returns = panel_ohlc_factory(40, 6, seed=207)["close"].pct_change()
    result = realized_volatility(returns, window=10, ddof=1, periods_per_year=252)
    assert_golden("factors.realized_volatility", {"seed": 207}, result, rtol=RTOL, atol=ATOL)


def test_golden_amihud_illiquidity(panel_ohlc_factory):
    panels = panel_ohlc_factory(40, 6, seed=208)
    returns = panels["close"].pct_change()
    result = amihud_illiquidity(returns, panels["volume"], window=10)
    assert_golden("factors.amihud_illiquidity", {"seed": 208}, result, rtol=RTOL, atol=ATOL)


def test_golden_value_ratio(panel_ohlc_factory):
    panels = panel_ohlc_factory(40, 6, seed=209)
    result = value_ratio(panels["close"], panels["volume"])
    assert_golden("factors.value_ratio", {"seed": 209}, result, rtol=RTOL, atol=ATOL)


def test_golden_combine_factors(panel_ohlc_factory):
    panels = panel_ohlc_factory(40, 6, seed=210)
    result = combine_factors(
        {"close": panels["close"], "volume": panels["volume"]},
        weights={"close": 2.0, "volume": 1.0},
    )
    assert_golden("factors.combine_factors", {"seed": 210}, result, rtol=RTOL, atol=ATOL)


def test_golden_decay_linear(panel_ohlc_factory):
    close = panel_ohlc_factory(30, 5, seed=211)["close"]
    result = decay_linear(close, window=8)
    assert_golden("factors.decay_linear", {"seed": 211}, result, rtol=RTOL, atol=ATOL)


def test_golden_ts_product(panel_ohlc_factory):
    close = panel_ohlc_factory(30, 5, seed=212)["close"] * 0.01 + 1.0
    result = ts_product(close, window=5)
    assert_golden("factors.ts_product", {"seed": 212}, result, rtol=RTOL, atol=ATOL)


def test_golden_ts_av_diff(panel_ohlc_factory):
    close = panel_ohlc_factory(30, 5, seed=213)["close"]
    result = ts_av_diff(close, window=8)
    assert_golden("factors.ts_av_diff", {"seed": 213}, result, rtol=RTOL, atol=ATOL)


def test_golden_quantile(panel_ohlc_factory):
    close = panel_ohlc_factory(30, 5, seed=214)["close"]
    assert_golden(
        "factors.quantile_no_window", {"seed": 214}, quantile(close, q=0.3), rtol=RTOL, atol=ATOL
    )
    assert_golden(
        "factors.quantile_rolling",
        {"seed": 214},
        quantile(close, q=0.3, window=8),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_vec_functions(panel_ohlc_factory):
    panels = panel_ohlc_factory(30, 5, seed=215)
    a, b, c = panels["close"], panels["open"], panels["volume"]
    assert_golden("factors.vec_avg", {"seed": 215}, vec_avg(a, b, c), rtol=RTOL, atol=ATOL)
    assert_golden("factors.vec_sum", {"seed": 215}, vec_sum(a, b, c), rtol=RTOL, atol=ATOL)
    assert_golden("factors.vec_min", {"seed": 215}, vec_min(a, b, c), rtol=RTOL, atol=ATOL)
    assert_golden("factors.vec_max", {"seed": 215}, vec_max(a, b, c), rtol=RTOL, atol=ATOL)
