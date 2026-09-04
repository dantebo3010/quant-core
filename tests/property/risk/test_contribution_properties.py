"""Property tests for quant_core.risk.contribution."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.risk.contribution import risk_contribution


def _random_weights_and_cov(seed, k):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.01, 1.0, size=k)
    weights = raw / raw.sum()
    a = rng.normal(size=(k, k * 3))
    cov = np.cov(a)
    return weights, cov


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_risk_contribution_sums_to_portfolio_vol(seed):
    k = int(np.random.default_rng(seed).integers(2, 8))
    weights, cov = _random_weights_and_cov(seed, k)
    port_vol, rc, _rc_pct = risk_contribution(weights, cov)
    assert rc.sum() == pytest.approx(port_vol, abs=1e-8)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_risk_contribution_pct_sums_to_one(seed):
    k = int(np.random.default_rng(seed).integers(2, 8))
    weights, cov = _random_weights_and_cov(seed, k)
    _port_vol, _rc, rc_pct = risk_contribution(weights, cov)
    assert rc_pct.sum() == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_risk_contribution_nonnegative_port_vol(seed):
    k = int(np.random.default_rng(seed).integers(2, 8))
    weights, cov = _random_weights_and_cov(seed, k)
    port_vol, _rc, _rc_pct = risk_contribution(weights, cov)
    assert port_vol >= 0.0
