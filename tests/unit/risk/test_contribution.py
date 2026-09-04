from __future__ import annotations

import numpy as np
import pytest

from quant_core.risk.contribution import risk_contribution


def test_risk_contribution_hand_computed_diagonal_cov():
    weights = np.array([0.5, 0.5])
    cov = np.diag([0.04, 0.09])  # vol 0.2 and 0.3
    port_vol, rc, rc_pct = risk_contribution(weights, cov)
    port_var = weights @ cov @ weights
    assert port_vol == pytest.approx(np.sqrt(port_var))
    np.testing.assert_allclose(rc.sum(), port_vol)
    np.testing.assert_allclose(rc_pct.sum(), 1.0)


def test_risk_contribution_equal_weight_diagonal_equal_vol_splits_evenly():
    weights = np.full(4, 0.25)
    cov = np.eye(4) * 0.04
    _port_vol, rc, rc_pct = risk_contribution(weights, cov)
    np.testing.assert_allclose(rc, np.full(4, rc[0]))
    np.testing.assert_allclose(rc_pct, np.full(4, 0.25))


def test_risk_contribution_zero_weights_gives_zero_everything():
    weights = np.zeros(3)
    cov = np.eye(3)
    port_vol, rc, rc_pct = risk_contribution(weights, cov)
    assert port_vol == 0.0
    np.testing.assert_allclose(rc, np.zeros(3))
    np.testing.assert_allclose(rc_pct, np.zeros(3))


def test_risk_contribution_single_asset_full_contribution():
    weights = np.array([1.0])
    cov = np.array([[0.25]])
    port_vol, rc, rc_pct = risk_contribution(weights, cov)
    assert port_vol == pytest.approx(0.5)
    np.testing.assert_allclose(rc, [0.5])
    np.testing.assert_allclose(rc_pct, [1.0])


def test_risk_contribution_higher_weight_higher_contribution():
    weights = np.array([0.8, 0.2])
    cov = np.eye(2) * 0.04
    _port_vol, rc, _rc_pct = risk_contribution(weights, cov)
    assert rc[0] > rc[1]
