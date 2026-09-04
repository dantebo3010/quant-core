"""Differential tests against analysis_v2/evaluation/robustness/redundancy.py,
analysis_v2/core/factor_correlation.py, and
analysis_v2/evaluation/statistics/ic/factor_correlation.py -- the B11
oracle sources. See docs/migration/inventory.md section 3, B11.
"""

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
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def redundancy():
    return require_analysis_v2_module("analysis_v2/evaluation/robustness/redundancy.py")


@pytest.fixture
def factor_correlation_core():
    return require_analysis_v2_module("analysis_v2/core/factor_correlation.py")


@pytest.fixture
def factor_correlation_ic():
    return require_analysis_v2_module("analysis_v2/evaluation/statistics/ic/factor_correlation.py")


def _random_corr(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k * 4))
    return np.corrcoef(a)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_effective_dimension_matches_source(redundancy, seed):
    corr = _random_corr(seed, k=int(np.random.default_rng(seed).integers(2, 8)))
    got = effective_dimension(corr)
    want = redundancy.compute_effective_dimension(corr)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_effective_number_of_bets_matches_source(factor_correlation_core, seed):
    k = int(np.random.default_rng(seed).integers(2, 8))
    corr = _random_corr(seed, k)
    labels = [f"f{i}" for i in range(k)]
    corr_df = pd.DataFrame(corr, index=labels, columns=labels)
    got = effective_number_of_bets(corr)
    want = factor_correlation_core.effective_number_of_bets(corr_df)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("threshold", [0.3, 0.6, 0.9])
def test_redundant_pairs_matches_source_pair_extraction(redundancy, seed, threshold):
    k = 8
    corr = _random_corr(seed, k)
    labels = [f"f{i}" for i in range(k)]
    corr_df = pd.DataFrame(corr, index=labels, columns=labels)

    # Reproduce detect_redundant_pairs' pair-extraction loop directly on a
    # precomputed corr_df (bypassing its panel-to-corr_matrix step, which
    # is business-shaped and out of this port's scope -- see module
    # docstring) to isolate and verify the shared extraction logic.
    want = []
    for i in range(k):
        for j in range(i + 1, k):
            c = corr_df.iloc[i, j]
            if not np.isnan(c) and abs(c) > threshold:
                want.append((labels[i], labels[j], float(c)))
    want.sort(key=lambda x: abs(x[2]), reverse=True)

    got = redundant_pairs(corr, labels, threshold=threshold)
    assert got == want


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_greedy_correlation_dedup_matches_source(factor_correlation_ic, seed):
    rng = np.random.default_rng(seed)
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)
    names = [f"f{i}" for i in range(6)]
    base = rng.normal(size=n)
    series = {}
    for i, name in enumerate(names):
        if i % 2 == 0:
            series[name] = pd.Series(base + rng.normal(0, 0.01, size=n), index=dates)
        else:
            series[name] = pd.Series(rng.normal(size=n), index=dates)

    factors = [{"name": name} for name in names]
    want_selected, want_redundant = factor_correlation_ic.dedup_by_correlation(
        factors, series, threshold=0.7
    )
    want_names = [f["name"] for f in want_selected]

    got_names, got_redundant = greedy_correlation_dedup(
        names, series, threshold=0.7, min_observations=10
    )
    assert got_names == want_names
    assert got_redundant == want_redundant
