"""Golden anchors for quant_core.timeseries.universe and .calendar.

These four are the corporate-action and membership primitives an A-share
consumer leans on (splits, dividends, delisting, index membership), so a
silent change in any of them silently changes every backtest that goes
through them.
"""

from __future__ import annotations

import pandas as pd

from quant_core.timeseries.calendar import shift_sessions
from quant_core.timeseries.universe import (
    adjust_for_dividends,
    adjust_for_splits,
    delisting_return,
    dynamic_universe_mask,
)
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12

_DATES = pd.bdate_range("2024-01-01", periods=12)


def _prices() -> pd.Series:
    return pd.Series(
        [10.0, 10.5, 11.0, 10.8, 11.2, 11.5, 5.9, 6.1, 6.0, 6.3, 6.2, 6.4], index=_DATES
    )


def test_golden_adjust_for_splits():
    # A 2-for-1 on the 7th bar: the raw series halves there by construction,
    # so a correct backward adjustment makes the adjusted series continuous.
    value = adjust_for_splits(_prices(), {_DATES[6]: 2.0})
    assert_golden(
        "timeseries.adjust_for_splits", {"ratio": 2.0, "at": 6}, value, rtol=RTOL, atol=ATOL
    )


def test_golden_adjust_for_splits_compounding():
    value = adjust_for_splits(_prices(), {_DATES[3]: 1.5, _DATES[6]: 2.0})
    assert_golden(
        "timeseries.adjust_for_splits_two",
        {"ratios": [1.5, 2.0], "at": [3, 6]},
        value,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_adjust_for_dividends():
    value = adjust_for_dividends(_prices(), {_DATES[4]: 0.30, _DATES[9]: 0.15})
    assert_golden(
        "timeseries.adjust_for_dividends",
        {"amounts": [0.30, 0.15], "at": [4, 9]},
        value,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_delisting_return():
    assert_golden(
        "timeseries.delisting_return",
        {"recovery_rates": [0.0, 0.35, 1.0]},
        [delisting_return(recovery_rate=r) for r in (0.0, 0.35, 1.0)],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_dynamic_universe_mask():
    # B is removed and later re-added -- a single-interval fixture would
    # not distinguish "membership interval" from "listed since".
    memberships = [
        ("A", _DATES[0], None),
        ("B", _DATES[0], _DATES[3]),
        ("B", _DATES[8], None),
        ("C", _DATES[5], _DATES[9]),
    ]
    mask = dynamic_universe_mask(memberships, _DATES)
    assert_golden(
        "timeseries.dynamic_universe_mask",
        {"symbols": ["A", "B", "C"]},
        mask.astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_shift_sessions():
    sessions = _DATES.to_numpy()
    forward = shift_sessions(sessions[:8], periods=2, sessions=sessions)
    backward = shift_sessions(sessions[4:], periods=-3, sessions=sessions)
    assert_golden(
        "timeseries.shift_sessions",
        {"periods": [2, -3]},
        [float(pd.Timestamp(d).value) for d in forward]
        + [float(pd.Timestamp(d).value) for d in backward],
        rtol=RTOL,
        atol=ATOL,
    )
