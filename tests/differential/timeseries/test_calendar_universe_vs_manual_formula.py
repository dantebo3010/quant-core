"""Differential tests for quant_core.timeseries.calendar/universe's
remaining 'none'-oracle functions against independent hand-derived
reference implementations. None of these has a third-party library
computing the same quantity under any name -- trading-calendar session
shifts, PIT universe membership, and split/dividend backward-adjustment
are business/data conventions, not published statistical formulas, but
each still has one unambiguous textbook definition (standard
multiplicative backward adjustment for splits and dividends; interval
membership for a dynamic universe) that this file re-derives via a
mechanically different code path than quant_core's own vectorized one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.calendar import shift_sessions
from quant_core.timeseries.universe import (
    adjust_for_dividends,
    adjust_for_splits,
    delisting_return,
    dynamic_universe_mask,
)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_shift_sessions_matches_manual_index_lookup(seed):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2024-01-02", periods=60).to_numpy()
    # independent path: a plain dict date -> position, not np.searchsorted
    position_of = {d: i for i, d in enumerate(sessions)}

    query_positions = rng.integers(5, 55, size=10)
    dates = sessions[query_positions]
    for periods in (-3, 0, 2, 5):
        ours = shift_sessions(dates, periods=periods, sessions=sessions)
        ref = np.array([sessions[position_of[d] + periods] for d in dates])
        np.testing.assert_array_equal(ours, ref)


def test_dynamic_universe_mask_matches_manual_interval_membership():
    dates = pd.bdate_range("2024-01-02", periods=10)
    memberships = [
        ("AAA", dates[0], dates[4]),
        ("AAA", dates[7], None),  # re-added, open-ended
        ("BBB", dates[2], dates[8]),
    ]
    ours = dynamic_universe_mask(memberships, dates)

    ref = pd.DataFrame(False, index=dates, columns=["AAA", "BBB"])
    for symbol, start, end in memberships:
        end_ts = pd.Timestamp(end) if end is not None else dates.max()
        for d in dates:
            if pd.Timestamp(start) <= d <= end_ts:
                ref.loc[d, symbol] = True
    pd.testing.assert_frame_equal(ours, ref)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_adjust_for_splits_matches_manual_backward_adjustment(seed):
    rng = np.random.default_rng(seed)
    n = 40
    dates = pd.bdate_range("2024-01-02", periods=n)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n))), index=dates)
    splits = {dates[15]: 2.0, dates[30]: 3.0}

    ours = adjust_for_splits(prices, splits)

    # Independent path: for each date, multiply by the product of every
    # split ratio whose ex-date is strictly after that date (a per-row
    # Python loop, not quant_core's own cumulative-factor construction).
    ref = prices.copy()
    for i, d in enumerate(dates):
        factor = 1.0
        for ex_date, ratio in splits.items():
            if ex_date > d:
                factor /= ratio
        ref.iloc[i] = prices.iloc[i] * factor
    np.testing.assert_allclose(ours.to_numpy(), ref.to_numpy(), rtol=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_adjust_for_dividends_matches_manual_backward_adjustment(seed):
    rng = np.random.default_rng(seed)
    n = 40
    dates = pd.bdate_range("2024-01-02", periods=n)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n))), index=dates)
    dividends = {dates[20]: 1.5, dates[32]: 0.8}

    ours = adjust_for_dividends(prices, dividends)

    ref = prices.copy()
    for ex_date, amount in dividends.items():
        prior = dates[dates < ex_date]
        reference_price = prices.loc[prior[-1]]
        factor = 1.0 - amount / reference_price
        for i, d in enumerate(dates):
            if d < ex_date:
                ref.iloc[i] = ref.iloc[i] * factor
    np.testing.assert_allclose(ours.to_numpy(), ref.to_numpy(), rtol=1e-10, atol=1e-12)


def test_delisting_return_matches_manual_formula():
    for recovery_rate in (0.0, 0.35, 1.0, 1.5):
        assert delisting_return(recovery_rate=recovery_rate) == pytest.approx(recovery_rate - 1.0)
