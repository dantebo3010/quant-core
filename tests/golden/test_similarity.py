"""Golden anchors for quant_core.evaluation.similarity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.evaluation.similarity import (
    effective_dimension,
    effective_number_of_bets,
    greedy_correlation_dedup,
    redundant_pairs,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def _random_corr(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k * 4))
    return np.corrcoef(a)


def test_golden_effective_dimension():
    corr = _random_corr(601, 6)
    result = effective_dimension(corr)
    assert_golden("evaluation.effective_dimension", {"seed": [601]}, result, rtol=RTOL, atol=ATOL)


def test_golden_effective_number_of_bets():
    corr = _random_corr(602, 6)
    result = effective_number_of_bets(corr)
    assert_golden(
        "evaluation.effective_number_of_bets", {"seed": [602]}, result, rtol=RTOL, atol=ATOL
    )


def test_golden_redundant_pairs():
    corr = _random_corr(603, 6)
    labels = [f"f{i}" for i in range(6)]
    result = redundant_pairs(corr, labels, threshold=0.3)
    # Golden anchors freeze numerical values (_harness.py's fallback path
    # only compares numeric arrays); label order is already covered by the
    # differential and unit tests, so only the correlation values plus the
    # integer label indices (not the label strings themselves) are frozen.
    flat = [float(labels.index(a)) for a, b, c in result]
    flat += [float(labels.index(b)) for a, b, c in result]
    flat += [c for a, b, c in result]
    assert_golden("evaluation.redundant_pairs", {"seed": [603]}, flat, rtol=RTOL, atol=ATOL)


def test_golden_greedy_correlation_dedup():
    rng = np.random.default_rng(604)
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
    selected, _redundant = greedy_correlation_dedup(
        names, series, threshold=0.7, min_observations=10
    )
    indices = [float(names.index(s)) for s in selected]
    assert_golden(
        "evaluation.greedy_correlation_dedup", {"seed": [604]}, indices, rtol=RTOL, atol=ATOL
    )
