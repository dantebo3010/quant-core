"""Property tests for quant_core.evaluation.ic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.ic import cross_sectional_ic, ic_ir, ic_positive_ratio


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ic_bounded_minus1_1(panel_factory, seed):
    factor = panel_factory(20, 15, seed=seed)
    returns = panel_factory(20, 15, seed=seed + 100)
    result = cross_sectional_ic(factor, returns, min_observations=5).dropna()
    assert (result >= -1 - 1e-9).all() and (result <= 1 + 1e-9).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ic_rank_invariant_to_monotonic_transform(panel_factory, seed):
    """Rank IC must be unchanged if the factor is monotonically transformed
    (e.g. squared after shifting positive), since Spearman only cares about
    order."""
    factor = panel_factory(15, 10, seed=seed) + 100.0  # make positive
    returns = panel_factory(15, 10, seed=seed + 50)
    transformed = factor**2  # monotonic for positive values
    a = cross_sectional_ic(factor, returns, min_observations=5)
    b = cross_sectional_ic(transformed, returns, min_observations=5)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), equal_nan=True, rtol=1e-8)


def test_ic_positive_ratio_bounded_0_1():
    for _ in range(5):
        rng = np.random.default_rng(_)
        s = pd.Series(rng.normal(size=50))
        r = ic_positive_ratio(s)
        assert 0.0 <= r <= 1.0


def test_ic_ir_sign_matches_mean_sign():
    ic_series = pd.Series([0.1, 0.2, 0.05, 0.15])
    assert ic_ir(ic_series) > 0
    ic_series_neg = -ic_series
    assert ic_ir(ic_series_neg) < 0
