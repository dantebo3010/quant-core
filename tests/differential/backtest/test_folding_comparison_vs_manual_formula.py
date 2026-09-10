"""Differential tests for the deterministic, convention-free half of
quant_core.backtest (per the package docstring: fold_events and
compare_paths/reconcile_vectorized_and_event_results) against independent
hand-derived references. backtest_weights/rebalance_backtest make their
own explicit convention choices (lag, turnover) and stay a 'none'-oracle
Tier-2 exception -- see docs/numerical-comparison.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.backtest.comparison import compare_paths, reconcile_vectorized_and_event_results
from quant_core.backtest.folding import fold_events


def test_fold_events_matches_manual_sequential_application():
    def transition(state: int, event: int) -> tuple[int, int]:
        new_state = state + event
        return new_state, new_state * 2  # an arbitrary snapshot derived from new_state

    events = [1, 2, 3, 4, 5]
    final_state, snapshots = fold_events(0, events, transition)

    ref_state = 0
    ref_snapshots = []
    for event in events:
        ref_state = ref_state + event
        ref_snapshots.append(ref_state * 2)

    assert final_state == ref_state
    assert snapshots == ref_snapshots
    assert len(snapshots) == len(events)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_compare_paths_matches_manual_normalization(seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=30)
    a = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=30))), index=dates, name="a")
    b = pd.Series(50.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=30))), index=dates, name="b")

    ours = compare_paths(a, b, normalize=True)
    ref_a = a / a.dropna().iloc[0]
    ref_b = b / b.dropna().iloc[0]
    np.testing.assert_allclose(ours["a"].to_numpy(), ref_a.to_numpy())
    np.testing.assert_allclose(ours["b"].to_numpy(), ref_b.to_numpy())

    raw = compare_paths(a, b, normalize=False)
    np.testing.assert_allclose(raw["a"].to_numpy(), a.to_numpy())
    np.testing.assert_allclose(raw["b"].to_numpy(), b.to_numpy())


def test_reconcile_vectorized_and_event_results_matches_manual_formula():
    dates = pd.bdate_range("2024-01-02", periods=10)
    vectorized = pd.Series(np.linspace(100, 110, 10), index=dates)
    event_driven = vectorized + np.array([0.0, 0.001, -0.001, 0.02, 0.0, 0.0, 0.0, -0.05, 0.0, 0.0])

    result = reconcile_vectorized_and_event_results(vectorized, event_driven, tolerance=0.01)

    diff = (vectorized - event_driven).abs()
    ref_max_abs_diff = float(diff.max())
    ref_matches = bool((diff <= 0.01).all())

    assert result.max_abs_diff == pytest.approx(ref_max_abs_diff)
    assert result.matches == ref_matches
    assert result.n_compared == len(vectorized)
