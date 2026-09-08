"""Property tests for quant_core.execution.sizing and .fills."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.execution.fills import fill_at_price, participation_fill
from quant_core.execution.sizing import (
    filter_minimum_notional,
    round_lots,
    target_quantities,
    trade_deltas,
)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_target_quantities_scales_linearly_with_equity(seed):
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(5))
    prices = rng.uniform(1.0, 100.0, size=5)
    q1 = target_quantities(weights, 1000.0, prices)
    q2 = target_quantities(weights, 2000.0, prices)
    np.testing.assert_allclose(q2, q1 * 2.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_trade_deltas_then_apply_recovers_target(seed):
    rng = np.random.default_rng(seed)
    current = rng.normal(size=6) * 100
    target = rng.normal(size=6) * 100
    delta = trade_deltas(current, target)
    np.testing.assert_allclose(current + delta, target)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_round_lots_toward_zero_never_exceeds_magnitude(seed):
    rng = np.random.default_rng(seed)
    quantities = rng.normal(size=10) * 500
    lot_sizes = rng.uniform(1.0, 50.0, size=10)
    result = round_lots(quantities, lot_sizes, method="toward_zero")
    assert np.all(np.abs(result) <= np.abs(quantities) + 1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_round_lots_result_is_always_a_lot_multiple(seed):
    rng = np.random.default_rng(seed)
    quantities = rng.normal(size=10) * 500
    lot_sizes = rng.uniform(1.0, 50.0, size=10)
    for method in ("toward_zero", "nearest", "away_from_zero"):
        result = round_lots(quantities, lot_sizes, method=method)
        ratio = result / lot_sizes
        np.testing.assert_allclose(ratio, np.round(ratio), atol=1e-8)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_filter_minimum_notional_never_increases_magnitude(seed):
    rng = np.random.default_rng(seed)
    trades = rng.normal(size=8) * 50
    prices = rng.uniform(1.0, 100.0, size=8)
    result = filter_minimum_notional(trades, prices, minimum=20.0)
    assert np.all(np.abs(result) <= np.abs(trades))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_filter_minimum_notional_kept_trades_meet_threshold(seed):
    rng = np.random.default_rng(seed)
    trades = rng.normal(size=8) * 50
    prices = rng.uniform(1.0, 100.0, size=8)
    result = filter_minimum_notional(trades, prices, minimum=20.0)
    kept = result != 0.0
    assert np.all(np.abs(result[kept]) * prices[kept] >= 20.0)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_fill_at_price_never_exceeds_available_quantity(seed):
    rng = np.random.default_rng(seed)
    quantity = float(rng.normal() * 100)
    available = float(rng.uniform(0.0, 50.0))
    price = float(rng.uniform(1.0, 100.0))
    result = fill_at_price(quantity, price, available_quantity=available)
    assert abs(result.filled_quantity) <= available + 1e-9
    assert abs(result.filled_quantity) <= abs(quantity) + 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_participation_fill_never_exceeds_rate_times_volume(seed):
    rng = np.random.default_rng(seed)
    quantity = float(rng.normal() * 1000)
    volume = float(rng.uniform(0.0, 10000.0))
    rate = float(rng.uniform(0.01, 1.0))
    result = participation_fill(quantity, volume, participation_rate=rate)
    assert abs(result) <= rate * volume + 1e-9
