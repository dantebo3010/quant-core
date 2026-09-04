"""Golden anchors for quant_core.execution.cost."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.execution.cost import (
    almgren_chriss_impact,
    estimate_capacity,
    participation_impact,
    tiered_slippage,
    turnover_cost,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_participation_impact():
    result = participation_impact(trade_value=250_000.0, adv=3_000_000.0, annualized_volatility=0.3, periods_per_year=252)
    assert_golden(
        "execution.participation_impact",
        {"trade_value": 250000.0, "adv": 3000000.0, "vol": 0.3},
        result,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_almgren_chriss_impact():
    result = almgren_chriss_impact(trade_value=250_000.0, adv_20d=3_000_000.0, daily_volatility=0.018)
    assert_golden(
        "execution.almgren_chriss_impact",
        {"trade_value": 250000.0, "adv_20d": 3000000.0, "daily_vol": 0.018},
        result,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_turnover_cost():
    rng = np.random.default_rng(801)
    symbols = [f"s{i}" for i in range(8)]
    w_before = pd.Series(rng.uniform(0, 0.1, size=8), index=symbols)
    w_after = pd.Series(rng.uniform(0, 0.1, size=8), index=symbols)
    prices = pd.Series(rng.uniform(5, 100, size=8), index=symbols)
    adv = pd.Series(rng.uniform(1e5, 1e7, size=8), index=symbols)
    vol = pd.Series(rng.uniform(0.01, 0.05, size=8), index=symbols)
    result = turnover_cost(w_before, w_after, prices, adv, vol, aum=1e7)
    assert_golden("execution.turnover_cost", {"seed": [801]}, result, rtol=RTOL, atol=ATOL)


def test_golden_tiered_slippage():
    percentiles = np.array([0.95, 0.8, 0.6, 0.4, 0.2, 0.05])
    tiers = [(0.9, 15.0), (0.7, 25.0), (0.5, 35.0), (0.3, 50.0)]
    result = tiered_slippage(percentiles, tiers=tiers, default_bps=80.0)
    assert_golden(
        "execution.tiered_slippage",
        {"percentiles": [0.95, 0.8, 0.6, 0.4, 0.2, 0.05]},
        list(result),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_estimate_capacity():
    result = estimate_capacity(1.2, [1e6, 5e6, 1e7, 5e7], [1.2, 1.1, 0.9, 0.5], max_decay_pct=0.25)
    assert_golden(
        "execution.estimate_capacity",
        {"baseline_sharpe": 1.2, "max_decay_pct": 0.25},
        float(result),
        rtol=RTOL,
        atol=ATOL,
    )
