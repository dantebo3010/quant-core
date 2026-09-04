"""Property tests for quant_core.factors.transforms and .group_ops."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.group_ops import group_mean, group_neutralize, group_rank
from quant_core.factors.transforms import bucket, normalize, pasteurize


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_normalize_abs_sums_to_one(series_factory, seed):
    s = series_factory(30, seed=seed) + 10.0  # avoid all-zero
    result = normalize(s)
    assert result.abs().sum() == pytest.approx(1.0, rel=1e-4)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pasteurize_never_widens_range(series_factory, seed):
    s = series_factory(50, seed=seed)
    result = pasteurize(s)
    assert result.max() <= s.max() + 1e-9
    assert result.min() >= s.min() - 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bucket_bounded(series_factory, seed):
    s = series_factory(30, seed=seed)
    result = bucket(s, n_buckets=6)
    assert (result >= 0).all() and (result <= 5).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_group_rank_bounded_0_1(seed):
    rng = np.random.default_rng(seed)
    s = pd.Series(rng.normal(size=40))
    group = pd.Series(rng.choice(["a", "b", "c"], size=40))
    result = group_rank(s, group=group)
    assert (result > 0).all() and (result <= 1).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_group_neutralize_group_means_are_zero(seed):
    rng = np.random.default_rng(seed)
    s = pd.Series(rng.normal(size=60))
    group = pd.Series(rng.choice(["a", "b", "c", "d"], size=60))
    result = group_neutralize(s, group=group)
    for g in group.unique():
        assert result[group == g].mean() == pytest.approx(0.0, abs=1e-9)


def test_group_mean_matches_manual_groupby():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    group = pd.Series(["x", "x", "y", "y"])
    result = group_mean(s, group=group)
    expected = s.groupby(group).transform("mean")
    pd.testing.assert_series_equal(result, expected)
