"""Differential tests against analysis_v2/factors/expression/phase2_ops.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.combine import vec_avg, vec_max, vec_min, vec_sum
from quant_core.factors.group_ops import (
    group_mean,
    group_neutralize,
    group_rank,
    group_zscore,
    vector_neut,
)
from quant_core.factors.transforms import (
    bucket,
    days_from_last_change,
    humpdecay,
    last_diff_value,
    normalize,
    pasteurize,
    quantile,
    ts_backfill,
    ts_ir,
    ts_kurtosis,
    ts_regression,
    ts_skewness,
)
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def p2():
    return require_analysis_v2_dotted("analysis_v2.factors.expression.phase2_ops")


def test_ts_skewness_matches_legacy(p2, series_factory):
    s = series_factory(40, seed=1)
    np.testing.assert_allclose(
        ts_skewness(s, window=10).to_numpy(), p2.ts_skewness(s, 10).to_numpy(), equal_nan=True
    )


def test_ts_kurtosis_matches_legacy(p2, series_factory):
    s = series_factory(40, seed=1)
    np.testing.assert_allclose(
        ts_kurtosis(s, window=10).to_numpy(), p2.ts_kurtosis(s, 10).to_numpy(), equal_nan=True
    )


def test_ts_ir_matches_legacy(p2, series_factory):
    s = series_factory(40, seed=2)
    np.testing.assert_allclose(
        ts_ir(s, window=8).to_numpy(), p2.ts_ir(s, 8).to_numpy(), equal_nan=True
    )


def test_ts_backfill_matches_legacy(p2, series_factory):
    s = series_factory(40, seed=3, holes=True)
    np.testing.assert_allclose(
        ts_backfill(s, window=5).to_numpy(), p2.ts_backfill(s, 5).to_numpy(), equal_nan=True
    )


def test_ts_regression_matches_legacy_all_rettypes(p2, series_factory):
    y = series_factory(40, seed=4)
    x = series_factory(40, seed=5)
    for rettype in (0, 1, 2, 3):
        ours = ts_regression(y, x, window=10, rettype=rettype)
        theirs = p2.ts_regression(y, x, 10, 0, rettype)
        np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True, rtol=1e-8)


def test_normalize_matches_legacy(p2, series_factory):
    s = series_factory(20, seed=6)
    np.testing.assert_allclose(normalize(s).to_numpy(), p2.normalize(s).to_numpy())


def test_pasteurize_matches_legacy(p2, series_factory):
    s = series_factory(40, seed=7)
    np.testing.assert_allclose(pasteurize(s).to_numpy(), p2.pasteurize(s).to_numpy())


def test_bucket_matches_legacy(p2, series_factory):
    s = series_factory(30, seed=8)
    np.testing.assert_array_equal(bucket(s, n_buckets=5).to_numpy(), p2.bucket(s, 5).to_numpy())


def test_days_from_last_change_matches_legacy(p2):
    s = pd.Series([1.0, 1.0, 2.0, 2.0, 2.0, 3.0])
    np.testing.assert_allclose(
        days_from_last_change(s).to_numpy(), p2.days_from_last_change(s).to_numpy()
    )


def test_last_diff_value_matches_legacy(p2, series_factory):
    s = series_factory(30, seed=9)
    np.testing.assert_allclose(
        last_diff_value(s, window=5).to_numpy(), p2.last_diff_value(s, 5).to_numpy(), equal_nan=True
    )


def test_humpdecay_matches_legacy(p2, series_factory):
    s = series_factory(30, seed=10)
    np.testing.assert_allclose(humpdecay(s, hump=0.02).to_numpy(), p2.humpdecay(s, 0.02).to_numpy())


def test_vector_neut_matches_legacy(p2, series_factory):
    y = series_factory(30, seed=11)
    x = series_factory(30, seed=12)
    np.testing.assert_allclose(
        vector_neut(y, x).to_numpy(), p2.vector_neut(y, x).to_numpy(), equal_nan=True
    )


def test_group_neutralize_matches_legacy(p2):
    s = pd.Series([1.0, 2.0, 10.0, 20.0])
    group = pd.Series(["a", "a", "b", "b"])
    np.testing.assert_allclose(
        group_neutralize(s, group=group).to_numpy(), p2.group_neutralize(s, group).to_numpy()
    )


def test_group_mean_matches_legacy(p2):
    s = pd.Series([1.0, 3.0, 10.0, 20.0])
    group = pd.Series(["a", "a", "b", "b"])
    np.testing.assert_allclose(
        group_mean(s, group=group).to_numpy(), p2.group_mean(s, group).to_numpy()
    )


def test_group_rank_matches_legacy(p2):
    s = pd.Series([1.0, 5.0, 3.0, 100.0, 50.0])
    group = pd.Series(["a", "a", "a", "b", "b"])
    np.testing.assert_allclose(
        group_rank(s, group=group).to_numpy(), p2.group_rank_cs(s, group).to_numpy()
    )


def test_group_zscore_matches_legacy(p2):
    s = pd.Series([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    group = pd.Series(["a", "a", "a", "b", "b", "b"])
    np.testing.assert_allclose(
        group_zscore(s, group=group).to_numpy(), p2.group_zscore_cs(s, group).to_numpy()
    )


# --- F3 additions ---


def test_quantile_no_window_matches_legacy(p2, series_factory):
    s = series_factory(30, seed=13)
    ours = quantile(s, q=0.3)
    theirs = p2.quantile(s, 0.3)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy())


def test_quantile_rolling_matches_legacy(p2, series_factory):
    s = series_factory(30, seed=14)
    ours = quantile(s, q=0.3, window=6)
    theirs = p2.quantile(s, 0.3, 6)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True)


def test_vec_avg_matches_legacy(p2, series_factory):
    a, b, c = series_factory(20, seed=15), series_factory(20, seed=16), series_factory(20, seed=17)
    np.testing.assert_allclose(vec_avg(a, b, c).to_numpy(), p2.vec_avg(a, b, c).to_numpy())


def test_vec_sum_matches_legacy(p2, series_factory):
    a, b, c = series_factory(20, seed=18), series_factory(20, seed=19), series_factory(20, seed=20)
    np.testing.assert_allclose(vec_sum(a, b, c).to_numpy(), p2.vec_sum(a, b, c).to_numpy())


def test_vec_min_matches_legacy(p2, series_factory):
    a, b, c = series_factory(20, seed=21), series_factory(20, seed=22), series_factory(20, seed=23)
    np.testing.assert_allclose(vec_min(a, b, c).to_numpy(), p2.vec_min(a, b, c).to_numpy())


def test_vec_max_matches_legacy(p2, series_factory):
    a, b, c = series_factory(20, seed=24), series_factory(20, seed=25), series_factory(20, seed=26)
    np.testing.assert_allclose(vec_max(a, b, c).to_numpy(), p2.vec_max(a, b, c).to_numpy())
