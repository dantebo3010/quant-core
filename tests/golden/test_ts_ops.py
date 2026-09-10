"""Golden anchors for quant_core.indicators.ts_ops."""

from __future__ import annotations

from quant_core.indicators.ts_ops import (
    bars_since,
    bars_since_count,
    cross,
    dma,
    ref,
    ts_all,
    ts_any,
    ts_argmax,
    ts_argmin,
    ts_corr,
    ts_count,
    ts_cov,
    ts_diff,
    ts_rank,
    ts_slope,
    ts_std,
    ts_sum,
    ts_zscore,
)
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_ts_sum_std(series_factory):
    s = series_factory(60, seed=601)
    assert_golden("indicators.ts_sum", {"seed": 601}, ts_sum(s, window=10), rtol=RTOL, atol=ATOL)
    assert_golden("indicators.ts_std", {"seed": 601}, ts_std(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_ts_slope(series_factory):
    s = series_factory(60, seed=602)
    assert_golden(
        "indicators.ts_slope", {"seed": 602}, ts_slope(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_ts_rank(series_factory):
    s = series_factory(60, seed=603)
    assert_golden("indicators.ts_rank", {"seed": 603}, ts_rank(s, window=15), rtol=RTOL, atol=ATOL)


def test_golden_bars_since(series_factory):
    # "above its own 10-bar mean", not "positive": series_factory produces
    # prices, which are positive at every bar, so `s > 0` froze an all-zero
    # anchor that could not have detected any drift in bars_since.
    s = series_factory(60, seed=604)
    cond = s > s.rolling(10).mean()
    assert_golden(
        "indicators.bars_since", {"seed": 604}, bars_since(cond).astype(float), rtol=RTOL, atol=ATOL
    )
    assert_golden(
        "indicators.bars_since_count",
        {"seed": 604},
        bars_since_count(cond).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_cross(series_factory):
    # A price series against its own moving average, not two independent
    # random walks: seeds 605/606 happened never to cross in 60 bars, so
    # the previous anchor froze an all-False series.
    x = series_factory(60, seed=605)
    y = x.rolling(10).mean()
    assert_golden(
        "indicators.cross", {"seed": [605, 606]}, cross(x, y).astype(float), rtol=RTOL, atol=ATOL
    )


def test_golden_ref_and_ts_diff(series_factory):
    s = series_factory(60, seed=601)
    assert_golden("indicators.ref", {"seed": 601}, ref(s, periods=3), rtol=RTOL, atol=ATOL)
    assert_golden("indicators.ts_diff", {"seed": 601}, ts_diff(s, periods=3), rtol=RTOL, atol=ATOL)


def test_golden_boolean_rolling_ops(series_factory):
    # A boolean condition with genuine runs of True and False, so ts_all
    # and ts_any cannot coincide: "above its own 10-bar mean".
    s = series_factory(60, seed=602)
    condition = s > s.rolling(10).mean()
    assert_golden(
        "indicators.ts_all",
        {"seed": 602},
        ts_all(condition, window=5).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "indicators.ts_any",
        {"seed": 602},
        ts_any(condition, window=5).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "indicators.ts_count", {"seed": 602}, ts_count(condition, window=5), rtol=RTOL, atol=ATOL
    )


def test_golden_dma(series_factory):
    s = series_factory(60, seed=607)
    assert_golden("indicators.dma_scalar", {"seed": 607}, dma(s, alpha=0.3), rtol=RTOL, atol=ATOL)
    alpha = (s.pct_change().abs().clip(upper=0.9) + 0.05).fillna(0.5)
    assert_golden("indicators.dma_array", {"seed": 607}, dma(s, alpha=alpha), rtol=RTOL, atol=ATOL)


def test_golden_ts_zscore(series_factory):
    s = series_factory(60, seed=608)
    assert_golden(
        "indicators.ts_zscore", {"seed": 608}, ts_zscore(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_ts_argmax_argmin(series_factory):
    s = series_factory(60, seed=609)
    assert_golden(
        "indicators.ts_argmax", {"seed": 609}, ts_argmax(s, window=10), rtol=RTOL, atol=ATOL
    )
    assert_golden(
        "indicators.ts_argmin", {"seed": 609}, ts_argmin(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_ts_corr_cov(series_factory):
    # ts_corr/ts_cov delegate directly to pandas' own rolling().corr()/
    # .cov() (see their docstrings) rather than computing the rolling
    # moments with quant_core's own arithmetic. That delegated C
    # implementation's summation order is not guaranteed bit-stable
    # across pandas/numpy/BLAS builds, so this anchor uses a looser,
    # explicitly justified rtol than the module default (RTOL = 1e-10)
    # -- widened once, from an observed ~2e-10 relative drift on a
    # pandas/numpy combination other than the one that recorded the
    # fixture, not tuned per-CI-run. Every other anchor in this file
    # computes its own arithmetic and keeps the tighter default.
    corr_cov_rtol = 1e-8
    x = series_factory(60, seed=610)
    y = series_factory(60, seed=611)
    assert_golden(
        "indicators.ts_corr",
        {"seed": [610, 611]},
        ts_corr(x, y, window=10),
        rtol=corr_cov_rtol,
        atol=ATOL,
    )
    assert_golden(
        "indicators.ts_cov",
        {"seed": [610, 611]},
        ts_cov(x, y, window=10),
        rtol=corr_cov_rtol,
        atol=ATOL,
    )
