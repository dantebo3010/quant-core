"""Differential tests against analysis_v2/factors/expression/functions.py's
ts_* / REF / DIFF / SLOPE / COUNT / EVERY / EXIST / BARSLAST /
BARSLASTCOUNT / CROSS family.
"""

from __future__ import annotations

import numpy as np
import pytest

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
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def fn():
    return require_analysis_v2_dotted("analysis_v2.factors.expression.functions")


def test_ref_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=1)
    np.testing.assert_allclose(
        ref(s, periods=3).to_numpy(), fn.REF(s, 3).to_numpy(), equal_nan=True
    )


def test_ts_diff_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=1)
    np.testing.assert_allclose(
        ts_diff(s, periods=2).to_numpy(), fn.DIFF(s, 2).to_numpy(), equal_nan=True
    )


def test_ts_sum_matches_legacy_ts_sum(fn, series_factory):
    s = series_factory(40, seed=2)
    np.testing.assert_allclose(
        ts_sum(s, window=5).to_numpy(), fn.ts_sum(s, 5).to_numpy(), equal_nan=True
    )


def test_ts_std_matches_legacy_ts_std(fn, series_factory):
    s = series_factory(40, seed=2)
    np.testing.assert_allclose(
        ts_std(s, window=5, ddof=1).to_numpy(), fn.ts_std(s, 5).to_numpy(), equal_nan=True
    )


def test_ts_slope_matches_legacy_SLOPE(fn, series_factory):
    s = series_factory(40, seed=3)
    np.testing.assert_allclose(
        ts_slope(s, window=6).to_numpy(), fn.SLOPE(s, 6).to_numpy(), equal_nan=True, rtol=1e-8
    )


def test_ts_rank_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=4)
    np.testing.assert_allclose(
        ts_rank(s, window=10).to_numpy(), fn.ts_rank(s, 10).to_numpy(), equal_nan=True
    )


def test_ts_count_matches_legacy_COUNT(fn, series_factory):
    cond = series_factory(40, seed=5) > 0
    np.testing.assert_allclose(
        ts_count(cond, window=5).to_numpy(), fn.COUNT(cond, 5).to_numpy(), equal_nan=True
    )


def test_ts_all_matches_legacy_EVERY(fn, series_factory):
    cond = series_factory(40, seed=6) > 0
    np.testing.assert_allclose(
        ts_all(cond, window=5).to_numpy(), fn.EVERY(cond, 5).to_numpy(), equal_nan=True
    )


def test_ts_any_matches_legacy_EXIST(fn, series_factory):
    cond = series_factory(40, seed=7) > 0
    np.testing.assert_allclose(
        ts_any(cond, window=5).to_numpy(), fn.EXIST(cond, 5).to_numpy(), equal_nan=True
    )


def test_bars_since_matches_legacy_BARSLAST(fn, series_factory):
    cond = series_factory(40, seed=8) > 0.5
    np.testing.assert_array_equal(bars_since(cond).to_numpy(), fn.BARSLAST(cond).to_numpy())


def test_bars_since_count_matches_legacy_BARSLASTCOUNT(fn, series_factory):
    cond = series_factory(40, seed=9) > 0.5
    np.testing.assert_array_equal(
        bars_since_count(cond).to_numpy(), fn.BARSLASTCOUNT(cond).to_numpy()
    )


def test_cross_matches_legacy_CROSS(fn, series_factory):
    x = series_factory(40, seed=10)
    y = series_factory(40, seed=11)
    np.testing.assert_array_equal(cross(x, y).to_numpy(), fn.CROSS(x, y).to_numpy())


# --- F3 additions ---


def test_dma_scalar_alpha_matches_legacy_DMA(fn, series_factory):
    s = series_factory(40, seed=12)
    np.testing.assert_allclose(dma(s, alpha=0.3).to_numpy(), fn.DMA(s, 0.3).to_numpy())


def test_dma_array_alpha_matches_legacy_DMA(fn, series_factory):
    s = series_factory(40, seed=13)
    alpha = (series_factory(40, seed=14).abs().clip(upper=0.9) + 0.05).clip(upper=1.0)
    np.testing.assert_allclose(
        dma(s, alpha=alpha).to_numpy(), fn.DMA(s, alpha).to_numpy(), rtol=1e-10
    )


def test_ts_zscore_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=15)
    np.testing.assert_allclose(
        ts_zscore(s, window=8).to_numpy(), fn.ts_zscore(s, 8).to_numpy(), equal_nan=True
    )


def test_ts_argmax_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=16)
    np.testing.assert_allclose(
        ts_argmax(s, window=8).to_numpy(), fn.ts_argmax(s, 8).to_numpy(), equal_nan=True
    )


def test_ts_argmin_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=17)
    np.testing.assert_allclose(
        ts_argmin(s, window=8).to_numpy(), fn.ts_argmin(s, 8).to_numpy(), equal_nan=True
    )


def test_ts_corr_matches_legacy(fn, series_factory):
    x = series_factory(40, seed=18)
    y = series_factory(40, seed=19)
    np.testing.assert_allclose(
        ts_corr(x, y, window=8).to_numpy(), fn.ts_corr(x, y, 8).to_numpy(), equal_nan=True
    )


def test_ts_cov_matches_legacy(fn, series_factory):
    x = series_factory(40, seed=20)
    y = series_factory(40, seed=21)
    np.testing.assert_allclose(
        ts_cov(x, y, window=8).to_numpy(), fn.ts_cov(x, y, 8).to_numpy(), equal_nan=True
    )
