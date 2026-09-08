from __future__ import annotations

import numpy as np
import pytest

from quant_core.attribution.brinson import brinson_attribution


def test_brinson_attribution_hand_computed_single_period():
    pw = np.array([[0.6, 0.4]])
    bw = np.array([[0.5, 0.5]])
    pr = np.array([[0.10, 0.02]])
    br = np.array([[0.08, 0.03]])
    result = brinson_attribution(pw, bw, pr, br)
    assert result.total_return == pytest.approx(0.013)
    assert result.allocation_return == pytest.approx(0.005)
    assert result.selection_return == pytest.approx(0.005)
    assert result.interaction_return == pytest.approx(0.003)


def test_brinson_attribution_identity_holds():
    rng = np.random.default_rng(0)
    n_periods, n_groups = 20, 4
    pw = rng.dirichlet(np.ones(n_groups), size=n_periods)
    bw = rng.dirichlet(np.ones(n_groups), size=n_periods)
    pr = rng.normal(0.0, 0.02, size=(n_periods, n_groups))
    br = rng.normal(0.0, 0.02, size=(n_periods, n_groups))
    result = brinson_attribution(pw, bw, pr, br)
    reconstructed = result.allocation_return + result.selection_return + result.interaction_return
    assert reconstructed == pytest.approx(result.total_return, abs=1e-10)


def test_brinson_attribution_per_group_effects_sum_to_totals():
    rng = np.random.default_rng(1)
    n_periods, n_groups = 15, 3
    pw = rng.dirichlet(np.ones(n_groups), size=n_periods)
    bw = rng.dirichlet(np.ones(n_groups), size=n_periods)
    pr = rng.normal(0.0, 0.01, size=(n_periods, n_groups))
    br = rng.normal(0.0, 0.01, size=(n_periods, n_groups))
    result = brinson_attribution(pw, bw, pr, br)
    assert result.allocation_by_group.sum() == pytest.approx(result.allocation_return)
    assert result.selection_by_group.sum() == pytest.approx(result.selection_return)
    assert result.interaction_by_group.sum() == pytest.approx(result.interaction_return)


def test_brinson_attribution_zero_active_weight_and_return_is_all_zero():
    pw = bw = np.array([[0.5, 0.5], [0.3, 0.7]])
    pr = br = np.array([[0.01, 0.02], [-0.01, 0.03]])
    result = brinson_attribution(pw, bw, pr, br)
    assert result.total_return == pytest.approx(0.0)
    assert result.allocation_return == pytest.approx(0.0)
    assert result.selection_return == pytest.approx(0.0)
    assert result.interaction_return == pytest.approx(0.0)


def test_brinson_attribution_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        brinson_attribution(np.ones((2, 2)), np.ones((2, 3)), np.ones((2, 2)), np.ones((2, 2)))


def test_brinson_attribution_rejects_empty_input():
    with pytest.raises(ValueError):
        brinson_attribution(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)))


def test_brinson_attribution_rejects_1d_input():
    with pytest.raises(ValueError):
        brinson_attribution(np.ones(3), np.ones(3), np.ones(3), np.ones(3))
