"""Differential tests for the Tier-1 arithmetic in
quant_core.execution.sizing/liquidity against independent hand-derived
reference formulas. Each is a single unambiguous formula per its own
docstring (target/trade sizing, lot rounding, a minimum-notional filter,
an ADV-participation cap) -- distinct from execution.fills' NaN/priority
conventions, which stay Tier 2.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.execution.liquidity import max_participation_weights
from quant_core.execution.sizing import (
    filter_minimum_notional,
    round_lots,
    target_quantities,
    trade_deltas,
)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_target_quantities_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    n = 8
    weights = rng.uniform(-0.2, 0.2, size=n)
    equity = 1_000_000.0
    prices = rng.uniform(10, 500, size=n)
    multipliers = rng.uniform(1, 5, size=n)

    ours_default = target_quantities(weights, equity, prices)
    ref_default = weights * equity / prices
    np.testing.assert_allclose(ours_default, ref_default, rtol=1e-10)

    ours_mult = target_quantities(weights, equity, prices, multipliers=multipliers)
    ref_mult = weights * equity / (prices * multipliers)
    np.testing.assert_allclose(ours_mult, ref_mult, rtol=1e-10)


def test_trade_deltas_matches_manual_formula():
    current = np.array([10.0, -5.0, 0.0])
    target = np.array([15.0, -5.0, 20.0])
    ours = trade_deltas(current, target)
    ref = target - current
    np.testing.assert_allclose(ours, ref)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_round_lots_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    quantities = rng.uniform(-995, 995, size=20)
    lot_size = 100.0

    toward_zero = round_lots(quantities, lot_size, method="toward_zero")
    ref_tz = np.trunc(quantities / lot_size) * lot_size
    np.testing.assert_allclose(toward_zero, ref_tz)

    nearest = round_lots(quantities, lot_size, method="nearest")
    ref_nearest = np.round(quantities / lot_size) * lot_size
    np.testing.assert_allclose(nearest, ref_nearest)

    away = round_lots(quantities, lot_size, method="away_from_zero")
    ratio = quantities / lot_size
    ref_away = np.sign(ratio) * np.ceil(np.abs(ratio)) * lot_size
    np.testing.assert_allclose(away, ref_away)


def test_filter_minimum_notional_matches_manual_formula():
    trades = np.array([5.0, -50.0, 200.0, -1.0])
    prices = np.array([10.0, 10.0, 10.0, 10.0])
    minimum = 100.0
    ours = filter_minimum_notional(trades, prices, minimum=minimum)
    notional = np.abs(trades) * prices
    ref = np.where(notional < minimum, 0.0, trades)
    np.testing.assert_allclose(ours, ref)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_max_participation_weights_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    adv = rng.uniform(1e5, 1e7, size=10)
    adv[0] = -1.0  # non-positive ADV -> zero cap, checked explicitly
    aum = 5e7
    max_participation = 0.1

    ours = max_participation_weights(adv, aum, max_participation=max_participation)
    ref = np.where(adv > 0, max_participation * adv / aum, 0.0)
    np.testing.assert_allclose(ours, ref, rtol=1e-10)
