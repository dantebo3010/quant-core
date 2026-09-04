"""Differential test against the inline inverse-volatility formula embedded
in analysis_v2/backtesting/optimization.py::risk_parity_optimization
(used there only as the SLSQP solver's ``x0`` initial guess, not exposed
as a standalone function) -- the B6 oracle source for
``inverse_volatility_weights``. A Carve extraction: this test monkeypatches
the source module's ``minimize`` to intercept the actual ``x0`` array the
source computes and passes to the solver, then compares it directly
against quant_core's standalone port. See docs/migration/inventory.md
section 3, B6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.portfolio.weights import inverse_volatility_weights
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def optimization():
    return require_analysis_v2_module("analysis_v2/backtesting/optimization.py")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_inverse_volatility_weights_matches_source_x0(optimization, seed, monkeypatch):
    rng = np.random.default_rng(seed)
    n_assets = 5
    dates = pd.bdate_range("2024-01-02", periods=60)
    returns = pd.DataFrame(
        rng.normal(0.0005, 0.02, size=(60, n_assets)),
        index=dates,
        columns=[f"a{i}" for i in range(n_assets)],
    )

    captured_x0 = {}
    real_minimize = optimization.minimize

    def spying_minimize(objective, x0, **kwargs):
        captured_x0["x0"] = np.array(x0)
        return real_minimize(objective, x0, **kwargs)

    monkeypatch.setattr(optimization, "minimize", spying_minimize)

    constraints = optimization.OptimizationConstraints()
    optimization.risk_parity_optimization(returns, constraints, use_shrinkage=False)

    assert "x0" in captured_x0
    got = inverse_volatility_weights(returns.std().to_numpy())
    np.testing.assert_allclose(got, captured_x0["x0"])
