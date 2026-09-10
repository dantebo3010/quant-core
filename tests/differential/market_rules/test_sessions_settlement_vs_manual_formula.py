"""Differential tests for the market_rules functions that are Tier 1
(a single unambiguous calendar/threshold algorithm) even though the
module as a whole is a Tier-2 exception (exchange-specific tradability
conventions like tradable_mask/sellable_quantity stay 'none' -- see
docs/numerical-comparison.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.market_rules.sessions import in_session, session_of
from quant_core.market_rules.settlement import settlement_date
from quant_core.market_rules.sizing import meets_minimum


def test_settlement_date_matches_manual_index_lookup():
    sessions = pd.bdate_range("2024-01-02", periods=30).to_numpy()
    position_of = {d: i for i, d in enumerate(sessions)}
    trade_dates = sessions[[0, 5, 10, 20]]

    for settlement_days in (1, 2, 3):
        ours = settlement_date(trade_dates, settlement_days=settlement_days, sessions=sessions)
        ref = np.array([sessions[position_of[d] + settlement_days] for d in trade_dates])
        np.testing.assert_array_equal(ours, ref)


def test_in_session_matches_manual_interval_membership():
    sessions = [
        (pd.Timestamp("2024-01-02 09:30"), pd.Timestamp("2024-01-02 11:30")),
        (pd.Timestamp("2024-01-02 13:00"), pd.Timestamp("2024-01-02 15:00")),
    ]
    timestamps = pd.to_datetime(
        [
            "2024-01-02 09:00",  # before any session
            "2024-01-02 10:00",  # in first
            "2024-01-02 12:00",  # gap between sessions
            "2024-01-02 14:00",  # in second
            "2024-01-02 15:00",  # exactly on the closing boundary (inclusive)
        ]
    )
    ours = in_session(timestamps, sessions)
    ref = np.array([any(start <= ts <= end for start, end in sessions) for ts in timestamps])
    np.testing.assert_array_equal(ours, ref)


def test_session_of_matches_manual_first_match_lookup():
    sessions = [
        (pd.Timestamp("2024-01-02 09:30"), pd.Timestamp("2024-01-02 11:30")),
        (pd.Timestamp("2024-01-02 13:00"), pd.Timestamp("2024-01-02 15:00")),
    ]
    timestamps = pd.to_datetime(
        ["2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 14:00", "2024-01-02 20:00"]
    )
    ours = session_of(timestamps, sessions)

    ref = []
    for ts in timestamps:
        match = next((i for i, (s, e) in enumerate(sessions) if s <= ts <= e), pd.NA)
        ref.append(match)
    for got, want in zip(ours.tolist(), ref, strict=True):
        if want is pd.NA:
            assert got is pd.NA or (isinstance(got, float) and np.isnan(got))
        else:
            assert got == want


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_meets_minimum_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    quantities = rng.uniform(-500, 500, size=15)
    prices = rng.uniform(1, 200, size=15)
    minimum_value = 1000.0

    ours = meets_minimum(quantities, prices, minimum_value=minimum_value)
    ref = np.abs(quantities) * prices >= minimum_value
    np.testing.assert_array_equal(ours, ref)
