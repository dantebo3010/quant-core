"""Golden anchors for quant_core.indicators.qlib_compat and wilder.

See docs/versioning.md section 5.
"""

from __future__ import annotations

from quant_core.indicators.qlib_compat import (
    qlib_corr,
    qlib_idxmax,
    qlib_idxmin,
    qlib_max,
    qlib_mean,
    qlib_min,
    qlib_ols_resi,
    qlib_ols_rsquare,
    qlib_ols_slope,
    qlib_quantile,
    qlib_rank_pct,
    qlib_std,
    qlib_sum,
)
from quant_core.indicators.wilder import (
    ema_seeded,
    wilder_mean_smooth,
    wilder_sum_smooth,
)
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_qlib_mean(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_mean", {"seed": 101}, qlib_mean(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_std(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_std", {"seed": 101}, qlib_std(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_sum(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_sum", {"seed": 101}, qlib_sum(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_max(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_max", {"seed": 101}, qlib_max(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_min(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_min", {"seed": 101}, qlib_min(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_idxmax(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_idxmax", {"seed": 101}, qlib_idxmax(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_idxmin(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_idxmin", {"seed": 101}, qlib_idxmin(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_rank_pct(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_rank_pct", {"seed": 101}, qlib_rank_pct(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_qlib_quantile(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_quantile",
        {"seed": 101},
        qlib_quantile(s, window=10, q=0.5),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_qlib_corr(series_factory):
    """Freeze rolling correlation, including the pandas 2.2.0 floor.

    pandas 2.2.0 ``Rolling.corr`` and the pandas that froze this file differ
    at index 16 of this fixture by 5.4e-12 absolute and 5.7e-10 relative.
    Absolute tolerance 1e-11 is one order above that library gap. A 1e-8
    move still fails.
    """
    x = series_factory(60, seed=101)
    y = series_factory(60, seed=202)
    assert_golden(
        "indicators.qlib_corr",
        {"seed_x": 101, "seed_y": 202},
        qlib_corr(x, y, window=10),
        rtol=RTOL,
        atol=1e-11,
    )


def test_golden_qlib_ols_slope(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_ols_slope",
        {"seed": 101},
        qlib_ols_slope(s, window=10),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_qlib_ols_rsquare(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_ols_rsquare",
        {"seed": 101},
        qlib_ols_rsquare(s, window=10),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_qlib_ols_resi(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.qlib_ols_resi", {"seed": 101}, qlib_ols_resi(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_ema_seeded(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.ema_seeded", {"seed": 101}, ema_seeded(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_wilder_mean_smooth(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.wilder_mean_smooth",
        {"seed": 101},
        wilder_mean_smooth(s, window=10),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_wilder_sum_smooth(series_factory):
    s = series_factory(60, seed=101)
    assert_golden(
        "indicators.wilder_sum_smooth",
        {"seed": 101},
        wilder_sum_smooth(s, window=10),
        rtol=RTOL,
        atol=ATOL,
    )
