"""Golden anchors for quant_core.risk (covariance, contribution)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.risk.contribution import risk_contribution
from quant_core.risk.covariance import (
    constant_correlation_shrinkage,
    effective_sample_size,
    eigenfactor_adjust,
    estimate_factor_cov,
    ewma_covariance,
    ledoit_wolf_shrinkage,
    newey_west_adjust,
    project_psd,
)
from quant_core.risk.exposure import (
    factor_exposure,
    historical_cvar,
    historical_var,
    scenario_returns,
    stress_pnl,
    tracking_error,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def _factor_returns(seed, n=100, k=4):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"f{i}" for i in range(k)]
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, k)), index=dates, columns=cols)


def test_golden_ewma_covariance():
    fr = _factor_returns(701)
    result = ewma_covariance(fr)
    assert_golden("risk.ewma_covariance", {"seed": [701]}, result, rtol=RTOL, atol=ATOL)


def test_golden_newey_west_adjust():
    fr = _factor_returns(702, n=150)
    cov = ewma_covariance(fr)
    result = newey_west_adjust(fr, cov)
    assert_golden("risk.newey_west_adjust", {"seed": [702]}, result, rtol=RTOL, atol=ATOL)


def test_golden_eigenfactor_adjust():
    fr = _factor_returns(703, n=100, k=3)
    cov = ewma_covariance(fr)
    result = eigenfactor_adjust(cov, n_periods=50, rng=np.random.default_rng(703), n_simulations=20)
    assert_golden("risk.eigenfactor_adjust", {"seed": [703]}, result, rtol=RTOL, atol=ATOL)


def test_golden_effective_sample_size():
    result = float(effective_sample_size(200, halflife=42.0))
    assert_golden(
        "risk.effective_sample_size", {"n": 200, "halflife": 42.0}, result, rtol=RTOL, atol=ATOL
    )


def test_golden_ledoit_wolf_shrinkage():
    rng = np.random.default_rng(704)
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(40, 6)))
    shrunk, shrinkage = ledoit_wolf_shrinkage(returns)
    flat = list(shrunk.flatten()) + [shrinkage]
    assert_golden(
        "risk.ledoit_wolf_shrinkage",
        {"seed": [704]},
        [float(x) for x in flat],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_risk_contribution():
    rng = np.random.default_rng(705)
    k = 5
    raw = rng.uniform(0.01, 1.0, size=k)
    weights = raw / raw.sum()
    a = rng.normal(size=(k, k * 3))
    cov = np.cov(a)
    port_vol, rc, rc_pct = risk_contribution(weights, cov)
    flat = [port_vol] + list(rc) + list(rc_pct)
    assert_golden(
        "risk.risk_contribution", {"seed": [705]}, [float(x) for x in flat], rtol=RTOL, atol=ATOL
    )


def test_golden_project_psd():
    rng = np.random.default_rng(706)
    a = rng.normal(0.0, 1.0, size=(5, 5))
    result = project_psd(a)
    flat = [float(x) for x in result.flatten()]
    assert_golden("risk.project_psd", {"seed": [706]}, flat, rtol=RTOL, atol=ATOL)


def test_golden_historical_var_and_cvar():
    rng = np.random.default_rng(707)
    returns = rng.normal(0.0, 0.02, size=200)
    var = historical_var(returns, level=0.95)
    cvar = historical_cvar(returns, level=0.95)
    assert_golden("risk.historical_var_cvar", {"seed": [707]}, [var, cvar], rtol=RTOL, atol=ATOL)


def test_golden_factor_exposure():
    rng = np.random.default_rng(708)
    weights = rng.dirichlet(np.ones(6))
    exposures = rng.normal(size=(6, 3))
    result = factor_exposure(weights, exposures)
    assert_golden(
        "risk.factor_exposure", {"seed": [708]}, [float(x) for x in result], rtol=RTOL, atol=ATOL
    )


def test_golden_tracking_error():
    rng = np.random.default_rng(709)
    a = rng.normal(size=(5, 20))
    sigma = np.cov(a)
    w = rng.dirichlet(np.ones(5))
    b = rng.dirichlet(np.ones(5))
    result = tracking_error(w, b, sigma)
    assert_golden("risk.tracking_error", {"seed": [709]}, result, rtol=RTOL, atol=ATOL)


def test_golden_stress_pnl_and_scenario_returns():
    rng = np.random.default_rng(710)
    exposures = rng.normal(size=(5, 3))
    positions = rng.normal(size=5)
    factor_shocks = rng.normal(size=(4, 3))
    asset_shocks = scenario_returns(exposures, factor_shocks)
    pnl = stress_pnl(positions, asset_shocks)
    flat = [float(x) for x in asset_shocks.flatten()] + [float(x) for x in pnl]
    assert_golden("risk.stress_pnl_scenario_returns", {"seed": [710]}, flat, rtol=RTOL, atol=ATOL)


def _golden_factor_returns(seed, k=4, n=300):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, k)), columns=[f"F{i}" for i in range(k)])


def test_golden_constant_correlation_shrinkage():
    returns = _golden_factor_returns(720, k=5, n=200)
    covariance, intensity = constant_correlation_shrinkage(returns)
    assert_golden(
        "risk.constant_correlation_shrinkage",
        {"seed": 720},
        [float(x) for x in covariance.flatten()] + [intensity],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_estimate_factor_cov():
    # eigenfactor_simulations is deliberately small: the anchor freezes the
    # pipeline's wiring against a fixed Generator, not a converged Monte
    # Carlo estimate, and a 1000-path default would make this the slowest
    # test in the suite for no extra assurance.
    returns = _golden_factor_returns(721)
    result = estimate_factor_cov(
        returns,
        rng=np.random.default_rng(99),
        halflife_vol=42.0,
        halflife_corr=200.0,
        newey_west_lags=5,
        eigenfactor_simulations=50,
    )
    assert_golden(
        "risk.estimate_factor_cov",
        {"seed": 721, "rng": 99, "sims": 50},
        [float(x) for x in result.to_numpy().flatten()],
        rtol=RTOL,
        atol=ATOL,
    )
