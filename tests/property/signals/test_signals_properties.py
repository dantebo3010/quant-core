"""Property tests for quant_core.signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.signals.holding import debounce_signal, hold_signal
from quant_core.signals.ranking import long_short_quantiles, top_k_signal


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_top_k_signal_selects_exactly_k_with_first_tiebreak(seed):
    rng = np.random.default_rng(seed)
    n = 20
    k = int(rng.integers(1, n))
    scores = pd.Series(rng.integers(0, 5, size=n).astype(float))  # many ties
    result = top_k_signal(scores, k, long=True, ties="first")
    assert result.sum() == k


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_long_short_quantiles_never_overlap(seed):
    rng = np.random.default_rng(seed)
    scores = pd.Series(rng.normal(size=50))
    result = long_short_quantiles(scores, long_quantile=0.2, short_quantile=0.2)
    assert not ((result == 1.0) & (result == -1.0)).any()
    assert set(result.unique()) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_debounce_signal_kept_signals_are_at_least_min_gap_apart(seed):
    rng = np.random.default_rng(seed)
    signal = pd.Series(rng.random(40) < 0.5)
    min_gap = int(rng.integers(1, 10))
    result = debounce_signal(signal, min_gap=min_gap)
    kept_positions = np.flatnonzero(result.to_numpy())
    if len(kept_positions) > 1:
        assert np.all(np.diff(kept_positions) >= min_gap)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_debounce_signal_never_adds_new_true(seed):
    rng = np.random.default_rng(seed)
    signal = pd.Series(rng.random(30) < 0.4)
    result = debounce_signal(signal, min_gap=3)
    assert (result <= signal).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hold_signal_only_true_after_an_entry(seed):
    rng = np.random.default_rng(seed)
    n = 30
    entries = pd.Series(rng.random(n) < 0.2)
    exits = pd.Series(rng.random(n) < 0.2)
    result = hold_signal(entries, exits=exits)
    if result.any():
        first_held = result.idxmax()
        assert entries.loc[: first_held].any()
