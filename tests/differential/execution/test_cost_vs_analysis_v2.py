"""Differential tests against analysis_v2/backtesting/market_impact.py and
cost_model.py::_adv_tier_slippage_bps -- the B14 oracle sources. See
docs/migration/inventory.md section 3, B14.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.execution.cost import (
    almgren_chriss_impact,
    estimate_capacity,
    participation_impact,
    participation_impact_series,
    tiered_slippage,
    turnover_cost,
)
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def market_impact():
    return require_analysis_v2_module("analysis_v2/backtesting/market_impact.py")


@pytest.fixture
def cost_model():
    return require_analysis_v2_module("analysis_v2/backtesting/cost_model.py")


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_participation_impact_matches_source(market_impact, seed):
    rng = np.random.default_rng(seed)
    trade_value = float(rng.uniform(0, 5e6))
    adv = float(rng.uniform(1, 5e6))
    vol = float(rng.uniform(0.05, 0.6))
    got = participation_impact(trade_value, adv, vol, periods_per_year=252)
    want = market_impact.estimate_market_impact(trade_value, adv, vol)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_participation_impact_series_matches_source(market_impact, seed):
    rng = np.random.default_rng(seed)
    n = 20
    trade_values = pd.Series(rng.uniform(0, 5e6, size=n))
    adv = pd.Series(rng.uniform(1, 5e6, size=n))
    vol = pd.Series(rng.uniform(0.05, 0.6, size=n))
    got = participation_impact_series(trade_values, adv, vol, periods_per_year=252)
    want = market_impact.estimate_market_impact_series(trade_values, adv, vol)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_almgren_chriss_impact_matches_source(market_impact, seed):
    rng = np.random.default_rng(seed)
    trade_value = float(rng.uniform(0, 5e6))
    adv = float(rng.uniform(1, 5e6))
    vol = float(rng.uniform(0.005, 0.05))
    got = almgren_chriss_impact(trade_value, adv, vol)
    want = market_impact.almgren_chriss_impact_bps(trade_value, adv, vol)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_turnover_cost_matches_source(market_impact, seed):
    rng = np.random.default_rng(seed)
    symbols = [f"s{i}" for i in range(10)]
    w_before = pd.Series(rng.uniform(0, 0.1, size=10), index=symbols)
    w_after = pd.Series(rng.uniform(0, 0.1, size=10), index=symbols)
    prices = pd.Series(rng.uniform(5, 100, size=10), index=symbols)
    adv = pd.Series(rng.uniform(1e5, 1e7, size=10), index=symbols)
    vol = pd.Series(rng.uniform(0.01, 0.05, size=10), index=symbols)
    aum = 1e7

    got = turnover_cost(w_before, w_after, prices, adv, vol, aum)
    want = market_impact.compute_turnover_cost(w_before, w_after, prices, adv, vol, aum)
    assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_estimate_capacity_matches_source(market_impact, seed):
    rng = np.random.default_rng(seed)
    aum_scenarios = sorted(rng.uniform(1e6, 1e9, size=6).tolist())
    sharpe_decay = sorted(rng.uniform(0.1, 1.0, size=6).tolist(), reverse=True)
    got = estimate_capacity(1.0, aum_scenarios, sharpe_decay, max_decay_pct=0.3)
    want = market_impact.estimate_capacity(1.0, aum_scenarios, sharpe_decay, max_decay_pct=0.3)
    if want is None:
        assert got is None
    else:
        assert got == pytest.approx(want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tiered_slippage_matches_source_default_table(cost_model, seed):
    rng = np.random.default_rng(seed)
    percentiles = rng.uniform(0.0, 1.0, size=50)
    tiers = [(0.9, 15.0), (0.7, 25.0), (0.5, 35.0), (0.3, 50.0)]
    got = tiered_slippage(percentiles, tiers=tiers, default_bps=80.0)
    want = cost_model._adv_tier_slippage_bps(percentiles)
    np.testing.assert_allclose(got, want)
