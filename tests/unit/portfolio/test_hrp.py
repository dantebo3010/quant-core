from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.hrp import hierarchical_risk_parity_weights


def test_hrp_two_uncorrelated_assets_is_inverse_variance():
    sigma = np.array([[1.0, 0.0], [0.0, 4.0]])
    result = hierarchical_risk_parity_weights(sigma)
    np.testing.assert_allclose(result.weights, [0.8, 0.2])


def test_hrp_weights_sum_to_one():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 30))
    sigma = np.cov(a)
    result = hierarchical_risk_parity_weights(sigma)
    assert result.weights.sum() == pytest.approx(1.0)


def test_hrp_weights_are_nonnegative():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(8, 40))
    sigma = np.cov(a)
    result = hierarchical_risk_parity_weights(sigma)
    assert (result.weights >= 0).all()


def test_hrp_single_asset():
    result = hierarchical_risk_parity_weights(np.array([[2.0]]))
    np.testing.assert_allclose(result.weights, [1.0])
    assert result.objective_value == pytest.approx(2.0)


def test_hrp_equal_variance_uncorrelated_is_equal_weight():
    sigma = np.eye(4)
    result = hierarchical_risk_parity_weights(sigma)
    np.testing.assert_allclose(result.weights, [0.25, 0.25, 0.25, 0.25])


def test_hrp_rejects_non_square():
    with pytest.raises(ValueError):
        hierarchical_risk_parity_weights(np.ones((2, 3)))


def test_hrp_rejects_non_positive_diagonal():
    sigma = np.array([[0.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        hierarchical_risk_parity_weights(sigma)


def test_hrp_beats_or_matches_equal_weight_variance_on_correlated_assets():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(5, 50))
    sigma = np.cov(a)
    result = hierarchical_risk_parity_weights(sigma)
    equal = np.full(5, 0.2)
    hrp_var = result.weights @ sigma @ result.weights
    equal_var = equal @ sigma @ equal
    assert hrp_var <= equal_var + 1e-8
