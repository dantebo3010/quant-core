"""Property tests for quant_core.portfolio.weights."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights


@pytest.mark.parametrize("n", [1, 2, 5, 10, 50])
def test_equal_weight_sums_to_one_and_nonnegative(n):
    w = equal_weight(n)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_inverse_volatility_weights_sums_to_one(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 10))
    vols = rng.uniform(0.01, 1.0, size=k)
    w = inverse_volatility_weights(vols)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_inverse_volatility_weights_monotonic_in_inverse_vol(seed):
    rng = np.random.default_rng(seed)
    vols = np.sort(rng.uniform(0.01, 1.0, size=6))
    w = inverse_volatility_weights(vols)
    # Sorted ascending vol -> descending weight.
    assert list(w) == sorted(w, reverse=True)
