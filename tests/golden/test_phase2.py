"""Golden anchors for quant_core.factors.transforms and .group_ops."""

from __future__ import annotations

import pandas as pd

from quant_core.factors.group_ops import (
    group_mean,
    group_neutralize,
    group_rank,
    group_vector_neut,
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
    ts_backfill,
    ts_ir,
    ts_kurtosis,
    ts_regression,
    ts_skewness,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_ts_transforms(series_factory):
    s = series_factory(50, seed=701)
    assert_golden(
        "factors.ts_skewness", {"seed": 701}, ts_skewness(s, window=10), rtol=RTOL, atol=ATOL
    )
    assert_golden("factors.ts_ir", {"seed": 701}, ts_ir(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_ts_regression(series_factory):
    y = series_factory(50, seed=702)
    x = series_factory(50, seed=703)
    assert_golden(
        "factors.ts_regression",
        {"seed": [702, 703]},
        ts_regression(y, x, window=10, rettype=1),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_normalize_pasteurize_bucket(series_factory):
    s = series_factory(30, seed=704)
    assert_golden("factors.normalize", {"seed": 704}, normalize(s), rtol=RTOL, atol=ATOL)
    assert_golden("factors.pasteurize", {"seed": 704}, pasteurize(s), rtol=RTOL, atol=ATOL)
    assert_golden(
        "factors.bucket", {"seed": 704}, bucket(s, n_buckets=5).astype(float), rtol=RTOL, atol=ATOL
    )


def test_golden_humpdecay(series_factory):
    s = series_factory(30, seed=705)
    assert_golden("factors.humpdecay", {"seed": 705}, humpdecay(s, hump=0.02), rtol=RTOL, atol=ATOL)


def test_golden_group_ops():
    s = pd.Series(range(20), dtype=float)
    group = pd.Series(["a", "b", "c", "d"] * 5)
    assert_golden(
        "factors.group_neutralize",
        {"n": 20},
        group_neutralize(s, group=group),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden("factors.group_rank", {"n": 20}, group_rank(s, group=group), rtol=RTOL, atol=ATOL)
    assert_golden(
        "factors.group_zscore", {"n": 20}, group_zscore(s, group=group), rtol=RTOL, atol=ATOL
    )


def test_golden_vector_neut(series_factory):
    y = series_factory(30, seed=706)
    x = series_factory(30, seed=707)
    assert_golden(
        "factors.vector_neut", {"seed": [706, 707]}, vector_neut(y, x), rtol=RTOL, atol=ATOL
    )


def test_golden_group_mean():
    s = pd.Series(range(20), dtype=float)
    group = pd.Series(["a", "b", "c", "d"] * 5)
    assert_golden("factors.group_mean", {"n": 20}, group_mean(s, group=group), rtol=RTOL, atol=ATOL)


def test_golden_group_vector_neut(series_factory):
    y = series_factory(40, seed=708)
    x = series_factory(40, seed=709)
    group = pd.Series(["a", "b", "c", "d"] * 10, index=y.index)
    value = group_vector_neut(y, x, group=group)
    assert_golden("factors.group_vector_neut", {"seed": [708, 709]}, value, rtol=RTOL, atol=ATOL)


def test_golden_ts_kurtosis(series_factory):
    s = series_factory(50, seed=701)
    assert_golden(
        "factors.ts_kurtosis", {"seed": 701}, ts_kurtosis(s, window=10), rtol=RTOL, atol=ATOL
    )


def test_golden_stepwise_transforms():
    # A deliberately step-shaped series: days_from_last_change and
    # last_diff_value are both about *when the value last moved*, so a
    # smooth random walk (where every observation differs) would freeze a
    # constant and prove nothing.
    s = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 1.0, 1.0, 1.0])
    assert_golden(
        "factors.days_from_last_change",
        {"kind": "step"},
        days_from_last_change(s),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "factors.last_diff_value",
        {"kind": "step"},
        last_diff_value(s, window=5),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_ts_backfill(series_factory):
    s = series_factory(50, seed=710, holes=True)
    assert_golden(
        "factors.ts_backfill", {"seed": 710}, ts_backfill(s, window=5), rtol=RTOL, atol=ATOL
    )
