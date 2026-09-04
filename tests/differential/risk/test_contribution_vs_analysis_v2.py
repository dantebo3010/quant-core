"""Differential tests against analysis_v2/backtesting/risk_decomp.py::
decompose_risk -- the B6 risk_contribution oracle source. See
docs/migration/inventory.md section 3, B6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.risk.contribution import risk_contribution
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def risk_decomp():
    return require_analysis_v2_module("analysis_v2/backtesting/risk_decomp.py")


def _weights_and_cov(seed, k):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.01, 1.0, size=k)
    weights = raw / raw.sum()
    a = rng.normal(size=(k, k * 3))
    cov = np.cov(a)
    return weights, cov


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_risk_contribution_matches_source(risk_decomp, seed):
    k = 5
    weights, cov = _weights_and_cov(seed, k)
    assets = [f"a{i}" for i in range(k)]

    got_vol, got_rc, got_rc_pct = risk_contribution(weights, cov)

    weights_dict = dict(zip(assets, weights, strict=True))
    cov_df = pd.DataFrame(cov, index=assets, columns=assets)
    want = risk_decomp.decompose_risk(weights_dict, cov_df)

    assert got_vol == pytest.approx(want.total_risk)
    for i, a in enumerate(assets):
        assert got_rc[i] == pytest.approx(want.risk_contributions[a])
        assert got_rc_pct[i] == pytest.approx(want.risk_contribution_pct[a])


def test_risk_contribution_zero_vol_matches_source(risk_decomp):
    k = 3
    weights = np.zeros(k)
    assets = [f"a{i}" for i in range(k)]
    cov = np.eye(k)

    got_vol, got_rc, got_rc_pct = risk_contribution(weights, cov)

    weights_dict = dict(zip(assets, weights, strict=True))
    cov_df = pd.DataFrame(cov, index=assets, columns=assets)
    want = risk_decomp.decompose_risk(weights_dict, cov_df)

    assert got_vol == pytest.approx(want.total_risk)
    for i, a in enumerate(assets):
        assert got_rc[i] == pytest.approx(want.risk_contributions[a])
        assert got_rc_pct[i] == pytest.approx(want.risk_contribution_pct[a])
