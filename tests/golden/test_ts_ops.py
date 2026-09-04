"""Golden anchors for quant_core.indicators.ts_ops."""

from __future__ import annotations

from quant_core.indicators.ts_ops import (
    bars_since,
    bars_since_count,
    cross,
    ts_rank,
    ts_slope,
    ts_std,
    ts_sum,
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
    assert_golden("indicators.ts_slope", {"seed": 602}, ts_slope(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_ts_rank(series_factory):
    s = series_factory(60, seed=603)
    assert_golden("indicators.ts_rank", {"seed": 603}, ts_rank(s, window=15), rtol=RTOL, atol=ATOL)


def test_golden_bars_since(series_factory):
    cond = series_factory(60, seed=604) > 0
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
    x = series_factory(60, seed=605)
    y = series_factory(60, seed=606)
    assert_golden("indicators.cross", {"seed": [605, 606]}, cross(x, y).astype(float), rtol=RTOL, atol=ATOL)
