"""Golden anchors for quant_core.timeseries.pit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.timeseries.pit import (
    mask_before_disclosure,
    survivorship_summary,
    trading_days_since_first_seen,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def _random_long_panel(seed, n_dates=20, n_symbols=8, drop_frac=0.1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i}" for i in range(n_symbols)]
    rows = [(d, s) for d in dates for s in symbols]
    rng.shuffle(rows)
    keep = int(len(rows) * (1 - drop_frac))
    rows = rows[:keep]
    df = (
        pd.DataFrame(rows, columns=["date", "symbol"])
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    return df


def test_golden_trading_days_since_first_seen():
    panel = _random_long_panel(901)
    result = trading_days_since_first_seen(panel["date"], panel["symbol"])
    assert_golden(
        "timeseries.trading_days_since_first_seen",
        {"seed": [901]},
        [float(x) for x in result],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_mask_before_disclosure():
    rng = np.random.default_rng(902)
    n = 30
    frame = pd.DataFrame({"factor": rng.normal(size=n)})
    as_of = pd.Series(pd.bdate_range("2024-01-02", periods=n))
    disclosure_date = pd.Series(
        pd.bdate_range("2024-01-01", periods=n)
        + pd.to_timedelta(rng.integers(-10, 10, size=n), unit="D")
    )
    result = mask_before_disclosure(frame, ["factor"], as_of=as_of, disclosure_date=disclosure_date)
    values = [None if pd.isna(v) else float(v) for v in result["factor"]]
    assert_golden(
        "timeseries.mask_before_disclosure", {"seed": [902]}, values, rtol=RTOL, atol=ATOL
    )


def test_golden_survivorship_summary():
    panel = _random_long_panel(903, drop_frac=0.25)
    result = survivorship_summary(
        panel["date"], panel["symbol"], medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    flat = [
        float(result["n_total_symbols"]),
        float(result["n_active_symbols"]),
        float(result["n_potentially_delisted"]),
        float(result["pct_last_returns_captured"]),
    ]
    assert_golden("timeseries.survivorship_summary", {"seed": [903]}, flat, rtol=RTOL, atol=ATOL)
