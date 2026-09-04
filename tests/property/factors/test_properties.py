"""Property tests for quant_core.factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.cross_section import cross_rank, cross_zscore, winsorize


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_cross_rank_bounded_0_1(panel_factory, seed):
    panel = panel_factory(20, 15, seed=seed)
    result = cross_rank(panel)
    valid = result.to_numpy()
    valid = valid[~np.isnan(valid)]
    assert (valid >= 0).all() and (valid <= 1).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_cross_rank_permutation_invariant_set(panel_factory, seed):
    """Shuffling the columns must not change the *set* of rank values on
    any date, only their assignment to symbols."""
    panel = panel_factory(10, 10, seed=seed)
    shuffled = panel[panel.columns[::-1]]
    a = cross_rank(panel).iloc[0].sort_values().to_numpy()
    b = cross_rank(shuffled).iloc[0].sort_values().to_numpy()
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cross_zscore_shift_invariant(panel_factory, seed):
    """zscore(x + c) == zscore(x) for a per-date constant additive shift."""
    panel = panel_factory(10, 10, seed=seed)
    shifted = panel + 100.0
    a = cross_zscore(panel).to_numpy()
    b = cross_zscore(shifted).to_numpy()
    np.testing.assert_allclose(a, b, equal_nan=True, rtol=1e-8)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cross_zscore_scale_invariant(panel_factory, seed):
    """zscore(k*x) == zscore(x) for k > 0 (both mean and std scale by k)."""
    panel = panel_factory(10, 10, seed=seed) + 10.0  # avoid exact zeros
    scaled = panel * 3.0
    a = cross_zscore(panel).to_numpy()
    b = cross_zscore(scaled).to_numpy()
    np.testing.assert_allclose(a, b, equal_nan=True, rtol=1e-8)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_winsorize_never_widens_range(panel_factory, seed):
    panel = panel_factory(10, 20, seed=seed)
    for method in ("quantile", "mad"):
        result = winsorize(panel, method=method)
        for date in panel.index:
            row = panel.loc[date].dropna()
            out = result.loc[date].dropna()
            if row.empty:
                continue
            assert out.max() <= row.max() + 1e-9
            assert out.min() >= row.min() - 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_winsorize_preserves_nan_positions(panel_factory, seed):
    panel = panel_factory(10, 20, seed=seed, holes=True)
    for method in ("quantile", "mad"):
        result = winsorize(panel, method=method)
        pd.testing.assert_frame_equal(panel.isna(), result.isna())
