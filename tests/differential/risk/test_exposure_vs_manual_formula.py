"""Differential tests for quant_core.risk.exposure's linear-algebra
primitives against an independent element-by-element reference (explicit
Python sums, not numpy's `@`/einsum), across several random seeds. No
library computes "factor_exposure"/"stress_pnl"/"scenario_returns" under
these names -- they are named linear-algebra compositions, not statistics
with a conventional home in TA-Lib/pandas-ta/empyrical/scipy.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.risk.exposure import factor_exposure, scenario_returns, stress_pnl, tracking_error


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_factor_exposure_matches_manual_sum(seed):
    rng = np.random.default_rng(seed)
    n_assets, n_factors = 12, 4
    weights = rng.normal(size=n_assets)
    exposures = rng.normal(size=(n_assets, n_factors))

    ours = factor_exposure(weights, exposures)
    ref = np.array(
        [sum(weights[i] * exposures[i, k] for i in range(n_assets)) for k in range(n_factors)]
    )
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_tracking_error_matches_manual_quadratic_form(seed):
    rng = np.random.default_rng(seed)
    n = 8
    w = rng.dirichlet(np.ones(n))
    b = rng.dirichlet(np.ones(n))
    A = rng.normal(size=(n, n))
    sigma = A @ A.T  # PSD

    ours = tracking_error(w, b, sigma)
    active = w - b
    ref_variance = sum(active[i] * sigma[i, j] * active[j] for i in range(n) for j in range(n))
    ref = float(np.sqrt(max(ref_variance, 0.0)))
    assert ours == pytest.approx(ref, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_stress_pnl_matches_manual_sum(seed):
    rng = np.random.default_rng(seed)
    n = 10
    positions = rng.normal(size=n)

    single_shock = rng.normal(size=n)
    ours_single = stress_pnl(positions, single_shock)
    ref_single = sum(single_shock[i] * positions[i] for i in range(n))
    assert ours_single == pytest.approx(ref_single, rel=1e-10)

    multi_shock = rng.normal(size=(6, n))
    ours_multi = stress_pnl(positions, multi_shock)
    ref_multi = np.array(
        [sum(multi_shock[s, i] * positions[i] for i in range(n)) for s in range(6)]
    )
    np.testing.assert_allclose(ours_multi, ref_multi, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_scenario_returns_matches_manual_sum(seed):
    rng = np.random.default_rng(seed)
    n_assets, n_factors = 9, 3
    exposures = rng.normal(size=(n_assets, n_factors))

    single_shock = rng.normal(size=n_factors)
    ours_single = scenario_returns(exposures, single_shock)
    ref_single = np.array(
        [sum(exposures[a, k] * single_shock[k] for k in range(n_factors)) for a in range(n_assets)]
    )
    np.testing.assert_allclose(ours_single, ref_single, rtol=1e-10, atol=1e-12)

    multi_shock = rng.normal(size=(5, n_factors))
    ours_multi = scenario_returns(exposures, multi_shock)
    ref_multi = np.array(
        [
            [
                sum(exposures[a, k] * multi_shock[s, k] for k in range(n_factors))
                for a in range(n_assets)
            ]
            for s in range(5)
        ]
    )
    np.testing.assert_allclose(ours_multi, ref_multi, rtol=1e-10, atol=1e-12)
