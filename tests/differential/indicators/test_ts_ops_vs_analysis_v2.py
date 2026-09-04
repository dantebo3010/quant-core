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
    ref,
    ts_all,
    ts_any,
    ts_count,
    ts_diff,
    ts_rank,
    ts_slope,
    ts_std,
    ts_sum,
)
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def fn():
    return require_analysis_v2_dotted("analysis_v2.factors.expression.functions")


def test_ref_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=1)
    np.testing.assert_allclose(ref(s, periods=3).to_numpy(), fn.REF(s, 3).to_numpy(), equal_nan=True)


def test_ts_diff_matches_legacy(fn, series_factory):
    s = series_factory(40, seed=1)
    np.testing.assert_allclose(ts_diff(s, periods=2).to_numpy(), fn.DIFF(s, 2).to_numpy(), equal_nan=True)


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
