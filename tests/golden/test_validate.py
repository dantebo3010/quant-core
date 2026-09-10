"""Golden anchors for quant_core.timeseries.validate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.timeseries.validate import (
    date_range_mask,
    duplicate_key_mask,
    field_discrepancy,
    null_key_mask,
    null_ratio,
    unit_sanity_mask,
    validate_ohlc,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_validate_ohlc():
    rng = np.random.default_rng(1001)
    n = 50
    df = pd.DataFrame(
        {
            "open": rng.uniform(1, 100, size=n),
            "high": rng.uniform(1, 100, size=n),
            "low": rng.uniform(1, 100, size=n),
            "close": rng.uniform(-5, 100, size=n),
        }
    )
    result = validate_ohlc(df["open"], df["high"], df["low"], df["close"])
    flat = [float(result["n_inconsistent"]), float(result["n_nonpositive"])]
    assert_golden("timeseries.validate_ohlc", {"seed": [1001]}, flat, rtol=RTOL, atol=ATOL)


def test_golden_null_and_duplicate_key_mask():
    rng = np.random.default_rng(1002)
    n = 40
    a = rng.integers(0, 10, size=n).astype(float)
    a[rng.choice(n, size=5, replace=False)] = np.nan
    frame = pd.DataFrame({"a": a, "b": rng.integers(0, 3, size=n)})
    null_mask = null_key_mask(frame, ["a", "b"])
    dup_mask = duplicate_key_mask(frame, ["a", "b"])
    flat = [float(x) for x in null_mask] + [float(x) for x in dup_mask]
    assert_golden(
        "timeseries.null_and_duplicate_key_mask", {"seed": [1002]}, flat, rtol=RTOL, atol=ATOL
    )


def test_golden_null_ratio():
    rng = np.random.default_rng(1003)
    values = rng.normal(size=100)
    mask = rng.random(100) < 0.4
    series = pd.Series(np.where(mask, np.nan, values))
    result = null_ratio(series)
    assert_golden("timeseries.null_ratio", {"seed": [1003]}, result, rtol=RTOL, atol=ATOL)


def test_golden_date_range_mask():
    rng = np.random.default_rng(1004)
    base = pd.Timestamp("2010-01-01")
    dates = pd.Series(base + pd.to_timedelta(rng.integers(-15000, 8000, size=50), unit="D"))
    result = date_range_mask(
        dates, min_date=pd.Timestamp("1990-01-01"), max_date=pd.Timestamp("2025-01-01")
    )
    assert_golden(
        "timeseries.date_range_mask",
        {"seed": [1004]},
        [float(x) for x in result],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_unit_sanity_mask():
    rng = np.random.default_rng(1005)
    values = pd.Series(rng.uniform(-2, 5, size=50))
    result = unit_sanity_mask(values, floor=1.0)
    assert_golden(
        "timeseries.unit_sanity_mask",
        {"seed": [1005]},
        [float(x) for x in result],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_field_discrepancy():
    result = field_discrepancy(100.0, 100.5, abs_tol=0.1, rel_tol=0.001)
    assert_golden(
        "timeseries.field_discrepancy",
        {"a": 100.0, "b": 100.5, "abs_tol": 0.1, "rel_tol": 0.001},
        [result[0], result[1], float(result[2])],
        rtol=RTOL,
        atol=ATOL,
    )
