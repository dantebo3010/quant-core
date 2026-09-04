"""Golden anchors for quant_core.factors.transforms and .group_ops."""

from __future__ import annotations

import pandas as pd

from quant_core.factors.group_ops import group_neutralize, group_rank, group_zscore, vector_neut
from quant_core.factors.transforms import (
    bucket,
    humpdecay,
    normalize,
    pasteurize,
    ts_ir,
    ts_regression,
    ts_skewness,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_ts_transforms(series_factory):
    s = series_factory(50, seed=701)
    assert_golden("factors.ts_skewness", {"seed": 701}, ts_skewness(s, window=10), rtol=RTOL, atol=ATOL)
    assert_golden("factors.ts_ir", {"seed": 701}, ts_ir(s, window=10), rtol=RTOL, atol=ATOL)


def test_golden_ts_regression(series_factory):
    y = series_factory(50, seed=702)
    x = series_factory(50, seed=703)
    assert_golden(
        "factors.ts_regression", {"seed": [702, 703]}, ts_regression(y, x, window=10, rettype=1), rtol=RTOL, atol=ATOL
    )


def test_golden_normalize_pasteurize_bucket(series_factory):
    s = series_factory(30, seed=704)
    assert_golden("factors.normalize", {"seed": 704}, normalize(s), rtol=RTOL, atol=ATOL)
    assert_golden("factors.pasteurize", {"seed": 704}, pasteurize(s), rtol=RTOL, atol=ATOL)
    assert_golden("factors.bucket", {"seed": 704}, bucket(s, n_buckets=5).astype(float), rtol=RTOL, atol=ATOL)


def test_golden_humpdecay(series_factory):
    s = series_factory(30, seed=705)
    assert_golden("factors.humpdecay", {"seed": 705}, humpdecay(s, hump=0.02), rtol=RTOL, atol=ATOL)


def test_golden_group_ops():
    s = pd.Series(range(20), dtype=float)
    group = pd.Series(["a", "b", "c", "d"] * 5)
    assert_golden("factors.group_neutralize", {"n": 20}, group_neutralize(s, group=group), rtol=RTOL, atol=ATOL)
    assert_golden("factors.group_rank", {"n": 20}, group_rank(s, group=group), rtol=RTOL, atol=ATOL)
    assert_golden("factors.group_zscore", {"n": 20}, group_zscore(s, group=group), rtol=RTOL, atol=ATOL)


def test_golden_vector_neut(series_factory):
    y = series_factory(30, seed=706)
    x = series_factory(30, seed=707)
    assert_golden("factors.vector_neut", {"seed": [706, 707]}, vector_neut(y, x), rtol=RTOL, atol=ATOL)
