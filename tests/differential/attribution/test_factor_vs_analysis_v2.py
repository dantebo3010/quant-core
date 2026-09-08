"""Differential test against analysis_v2/backtesting/attribution.py::
factor_attribution -- the oracle for quant_core.attribution.factor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.attribution.factor import factor_return_attribution
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def attribution_module():
    return require_analysis_v2_module("analysis_v2/backtesting/attribution.py")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_factor_return_attribution_matches_analysis_v2(attribution_module, seed):
    rng = np.random.default_rng(seed)
    n, k = 60, 3
    dates = pd.bdate_range("2024-01-02", periods=n)
    factor_names = [f"factor_{i}" for i in range(k)]
    x = rng.normal(0.0, 0.01, size=(n, k))
    betas = np.array([0.8, -0.3, 1.2])
    y = 0.0003 + x @ betas + rng.normal(0.0, 0.002, size=n)
    risk_free_rate = 0.03
    periods_per_year = 252.0

    result = factor_return_attribution(
        y, x, periods_per_year=periods_per_year, risk_free_rate=risk_free_rate
    )

    oracle = attribution_module.factor_attribution(
        pd.Series(y, index=dates),
        pd.DataFrame(x, index=dates, columns=factor_names),
        risk_free_rate=risk_free_rate,
    )

    assert result.alpha_annualized == pytest.approx(oracle.alpha_annualized, abs=1e-8)
    for i, name in enumerate(factor_names):
        assert result.factor_loadings[i] == pytest.approx(oracle.factor_loadings[name], abs=1e-8)
        assert result.factor_contributions[i] == pytest.approx(
            oracle.factor_contributions[name], abs=1e-8
        )
    assert result.r_squared == pytest.approx(oracle.r_squared, abs=1e-8)
    assert result.residual_volatility == pytest.approx(oracle.residual_volatility, abs=1e-6)
