"""Golden anchors for quant_core.execution.cost."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.execution.cost import (
    almgren_chriss_impact,
    estimate_capacity,
    participation_impact,
    participation_impact_series,
    tiered_slippage,
    turnover_cost,
)
from quant_core.execution.fills import fill_at_price, participation_fill
from quant_core.execution.liquidity import max_participation_weights
from quant_core.execution.sizing import (
    filter_minimum_notional,
    round_lots,
    target_quantities,
    trade_deltas,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_participation_impact():
    result = participation_impact(
        trade_value=250_000.0, adv=3_000_000.0, annualized_volatility=0.3, periods_per_year=252
    )
    assert_golden(
        "execution.participation_impact",
        {"trade_value": 250000.0, "adv": 3000000.0, "vol": 0.3},
        result,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_almgren_chriss_impact():
    result = almgren_chriss_impact(
        trade_value=250_000.0, adv_20d=3_000_000.0, daily_volatility=0.018
    )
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


def test_golden_target_quantities_and_trade_deltas():
    rng = np.random.default_rng(802)
    weights = rng.dirichlet(np.ones(6))
    prices = rng.uniform(5.0, 200.0, size=6)
    current = rng.normal(size=6) * 50
    target = target_quantities(weights, 100_000.0, prices)
    delta = trade_deltas(current, target)
    flat = [float(x) for x in target] + [float(x) for x in delta]
    assert_golden(
        "execution.target_quantities_trade_deltas", {"seed": [802]}, flat, rtol=RTOL, atol=ATOL
    )


def test_golden_round_lots():
    rng = np.random.default_rng(803)
    quantities = rng.normal(size=8) * 500
    lot_sizes = rng.uniform(1.0, 50.0, size=8)
    results = []
    for method in ("toward_zero", "nearest", "away_from_zero"):
        results.extend(float(x) for x in round_lots(quantities, lot_sizes, method=method))
    assert_golden("execution.round_lots", {"seed": [803]}, results, rtol=RTOL, atol=ATOL)


def test_golden_filter_minimum_notional():
    rng = np.random.default_rng(804)
    trades = rng.normal(size=8) * 50
    prices = rng.uniform(1.0, 100.0, size=8)
    result = filter_minimum_notional(trades, prices, minimum=20.0)
    assert_golden(
        "execution.filter_minimum_notional",
        {"seed": [804]},
        [float(x) for x in result],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_fill_at_price_and_participation_fill():
    fill = fill_at_price(37.5, 12.25, available_quantity=20.0)
    participation = participation_fill(-500.0, bar_volume=4000.0, participation_rate=0.05)
    flat = [fill.filled_quantity, fill.notional, participation]
    assert_golden("execution.fill_at_price_participation_fill", {}, flat, rtol=RTOL, atol=ATOL)


def test_golden_participation_impact_series():
    symbols = ["A", "B", "C", "D"]
    trade_values = pd.Series([1.0e6, 5.0e5, 2.0e6, 1.0e5], index=symbols)
    adv = pd.Series([2.0e7, 4.0e6, 1.0e8, 3.0e5], index=symbols)
    vol = pd.Series([0.25, 0.40, 0.18, 0.60], index=symbols)
    value = participation_impact_series(trade_values, adv, vol, periods_per_year=252)
    assert_golden(
        "execution.participation_impact_series",
        {"symbols": symbols},
        value,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_max_participation_weights():
    adv = np.array([2.0e7, 4.0e6, 1.0e8, 3.0e5])
    value = max_participation_weights(adv, aum=5.0e7, max_participation=0.1)
    assert_golden(
        "execution.max_participation_weights",
        {"adv": list(adv), "aum": 5.0e7},
        list(value),
        rtol=RTOL,
        atol=ATOL,
    )
