"""Property tests for quant_core.evaluation.similarity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.similarity import (
    effective_dimension,
    effective_number_of_bets,
    greedy_correlation_dedup,
    redundant_pairs,
)


def _random_corr(rng, k):
    a = rng.normal(size=(k, k * 3))
    corr = np.corrcoef(a)
    return corr


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_effective_dimension_bounded_between_1_and_k(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 8))
    corr = _random_corr(rng, k)
    result = effective_dimension(corr)
    assert 1.0 - 1e-6 <= result <= k + 1e-6


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_effective_number_of_bets_bounded_between_1_and_k(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 8))
    corr = _random_corr(rng, k)
    result = effective_number_of_bets(corr)
    assert 1.0 - 1e-6 <= result <= k + 1e-6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_redundant_pairs_all_below_threshold_when_uncorrelated(seed):
    corr = np.eye(6)
    assert redundant_pairs(corr, [f"f{i}" for i in range(6)], threshold=0.5) == []


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_redundant_pairs_sorted_descending_by_abs_correlation(seed):
    rng = np.random.default_rng(seed)
    k = 6
    corr = _random_corr(rng, k)
    pairs = redundant_pairs(corr, [f"f{i}" for i in range(k)], threshold=0.0)
    abs_corrs = [abs(c) for _, _, c in pairs]
    assert abs_corrs == sorted(abs_corrs, reverse=True)


@pytest.mark.parametrize("seed", range(10))
def test_greedy_correlation_dedup_selected_subset_of_names(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 6))
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)
    names = [f"f{i}" for i in range(k)]
    series = {name: pd.Series(rng.normal(size=n), index=dates) for name in names}
    selected, redundant_map = greedy_correlation_dedup(
        names, series, threshold=0.5, min_observations=10
    )
    assert set(selected) <= set(names)
    assert set(redundant_map) <= set(names)
    assert set(selected) | set(redundant_map) == set(names)
    assert set(selected).isdisjoint(set(redundant_map))


@pytest.mark.parametrize("seed", range(5))
def test_greedy_correlation_dedup_identical_series_all_but_first_dropped(seed):
    rng = np.random.default_rng(seed)
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)
    base = pd.Series(rng.normal(size=n), index=dates)
    names = ["a", "b", "c", "d"]
    series = {name: base.copy() for name in names}
    selected, redundant_map = greedy_correlation_dedup(
        names, series, threshold=0.99, min_observations=10
    )
    assert selected == ["a"]
    assert set(redundant_map) == {"b", "c", "d"}
