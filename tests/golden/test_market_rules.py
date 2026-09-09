"""Golden anchors for quant_core.market_rules.

ADR-0005 keeps every regulatory *value* out of core, so the fixtures below
supply A-share-shaped rule values (a 10% board limit, T+1 settlement, a
100-share lot, the 09:30-11:30 / 13:00-15:00 session pair) as inputs. What
is frozen is core's judgment given those values -- including the two
missing-data conventions the module documents and a consumer can be bitten
by: a NaN threshold means "cannot evaluate, do not block", and suspension
is inferred from ``volume <= 0`` rather than from an absent bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.market_rules.sessions import in_session, session_of
from quant_core.market_rules.settlement import sellable_quantity, settlement_date
from quant_core.market_rules.sizing import meets_minimum, round_to_lot
from quant_core.market_rules.tradability import is_buyable, is_sellable, tradable_mask
from tests.golden._harness import assert_golden

RTOL = 1e-12
ATOL = 1e-12

# One bar per case: normal, sealed at the up limit, sealed at the down
# limit, suspended (zero volume), a bar whose limits are unknown (NaN),
# and a bar with no price at all.
_CLOSE = np.array([10.00, 11.00, 9.00, 10.00, 10.00, np.nan])
_UP_LIMIT = np.array([11.00, 11.00, 11.00, 11.00, np.nan, 11.00])
_DOWN_LIMIT = np.array([9.00, 9.00, 9.00, 9.00, np.nan, 9.00])
_VOLUME = np.array([1.2e6, 3.0e5, 4.0e5, 0.0, 8.0e5, 0.0])


def test_golden_tradability():
    buyable = is_buyable(_CLOSE, up_limit=_UP_LIMIT, volume=_VOLUME)
    assert_golden(
        "market_rules.is_buyable", {"cases": 6}, [float(x) for x in buyable], rtol=RTOL, atol=ATOL
    )
    sellable = is_sellable(_CLOSE, down_limit=_DOWN_LIMIT, volume=_VOLUME)
    assert_golden(
        "market_rules.is_sellable", {"cases": 6}, [float(x) for x in sellable], rtol=RTOL, atol=ATOL
    )


def test_golden_tradable_mask_sides():
    long_side = tradable_mask(
        _CLOSE, side="long", up_limit=_UP_LIMIT, down_limit=_DOWN_LIMIT, volume=_VOLUME
    )
    short_side = tradable_mask(
        _CLOSE, side="short", up_limit=_UP_LIMIT, down_limit=_DOWN_LIMIT, volume=_VOLUME
    )
    assert_golden(
        "market_rules.tradable_mask",
        {"cases": 6},
        [float(x) for x in long_side] + [float(x) for x in short_side],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_tradability_tolerance_band():
    # 10.989 is 0.1% below an 11.00 limit: inside the default tolerance
    # band, so it counts as sealed. This is the anchor that pins the
    # tolerance convention itself, which analysis_v2 and
    # short-alpha-admission implement with different (but numerically
    # close) formulas -- see the module docstring.
    close = np.array([10.989, 10.980, 11.000])
    up_limit = np.full(3, 11.00)
    assert_golden(
        "market_rules.tolerance_band",
        {"close": [10.989, 10.980, 11.000], "limit": 11.0},
        [float(x) for x in is_buyable(close, up_limit=up_limit)],
        rtol=RTOL,
        atol=ATOL,
    )


def _sessions() -> np.ndarray:
    # A stretch of trading days spanning two weekends and a month end, so
    # T+1 is never "tomorrow's calendar date" for the Friday entries.
    days = pd.bdate_range("2024-01-25", "2024-02-08")
    return days.to_numpy()


def test_golden_settlement_date():
    sessions = _sessions()
    settled = settlement_date(sessions[:8], settlement_days=1, sessions=sessions)
    settled_t2 = settlement_date(sessions[:8], settlement_days=2, sessions=sessions)
    assert_golden(
        "market_rules.settlement_date",
        {"days": 8},
        [float(pd.Timestamp(d).value) for d in settled]
        + [float(pd.Timestamp(d).value) for d in settled_t2],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_sellable_quantity():
    sessions = _sessions()
    # Three lots bought on consecutive sessions, asked about on the third:
    # under T+1 only the first two have settled.
    lots = [
        (sessions[0], 1000.0),
        (sessions[1], 500.0),
        (sessions[2], 300.0),
    ]
    values = [
        sellable_quantity(lots, as_of=sessions[2], settlement_days=1, sessions=sessions),
        sellable_quantity(lots, as_of=sessions[3], settlement_days=1, sessions=sessions),
        sellable_quantity(lots, as_of=sessions[0], settlement_days=1, sessions=sessions),
    ]
    assert_golden("market_rules.sellable_quantity", {"lots": 3}, values, rtol=RTOL, atol=ATOL)


def test_golden_lot_and_minimum():
    quantities = np.array([1234.0, 99.0, -1250.0, 100.0])
    prices = np.array([10.0, 50.0, 8.0, 3.0])
    assert_golden(
        "market_rules.round_to_lot",
        {"quantities": list(quantities), "lot": 100},
        [float(x) for x in round_to_lot(quantities, 100)],
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "market_rules.meets_minimum",
        {"minimum_value": 5000.0},
        [float(x) for x in meets_minimum(quantities, prices, minimum_value=5000.0)],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_sessions():
    day = "2024-01-25 "
    sessions = [
        (day + "09:30", day + "11:30"),
        (day + "13:00", day + "15:00"),
    ]
    stamps = pd.to_datetime(
        [
            day + "09:29",
            day + "09:30",
            day + "10:15",
            day + "12:00",
            day + "13:00",
            day + "15:00",
            day + "15:01",
        ]
    )
    assert_golden(
        "market_rules.in_session",
        {"n": 7},
        [float(x) for x in in_session(stamps, sessions)],
        rtol=RTOL,
        atol=ATOL,
    )
    resolved = session_of(stamps, sessions)
    assert_golden(
        "market_rules.session_of",
        {"n": 7},
        [float(x) if pd.notna(x) else float("nan") for x in resolved],
        rtol=RTOL,
        atol=ATOL,
    )
