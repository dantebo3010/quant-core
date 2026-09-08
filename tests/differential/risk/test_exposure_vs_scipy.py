"""Differential test for historical_var/historical_cvar against the
closed-form analytic VaR/CVaR of a known normal distribution (via
scipy.stats.norm) -- the empirical estimator should converge to the
analytic value as the sample grows. No repo has these as a byte-portable
function to compare against (analysis_v2 keeps this logic embedded in
report-generation code, not a standalone function), so the analytic
distribution is the independent oracle, per ADR-0006's "no consumer
needed, but need an independent expected result" tier-1 rule.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.risk.exposure import historical_cvar, historical_var

scipy_stats = pytest.importorskip("scipy.stats")


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
@pytest.mark.parametrize("seed", [1, 2])
def test_historical_var_converges_to_normal_analytic_value(level, seed):
    rng = np.random.default_rng(seed)
    mu, sigma = 0.0005, 0.02
    returns = rng.normal(mu, sigma, size=200_000)

    z = scipy_stats.norm.ppf(1.0 - level)
    analytic_var = -(mu + sigma * z)

    got = historical_var(returns, level=level)
    assert got == pytest.approx(analytic_var, abs=5e-4)


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
@pytest.mark.parametrize("seed", [1, 2])
def test_historical_cvar_converges_to_normal_analytic_value(level, seed):
    rng = np.random.default_rng(seed)
    mu, sigma = 0.0005, 0.02
    returns = rng.normal(mu, sigma, size=200_000)

    z = scipy_stats.norm.ppf(level)
    analytic_cvar = -(mu - sigma * scipy_stats.norm.pdf(z) / (1.0 - level))

    got = historical_cvar(returns, level=level)
    assert got == pytest.approx(analytic_cvar, abs=1e-3)
