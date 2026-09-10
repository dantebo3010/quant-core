"""Property tests for quant_core.timeseries.validate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.validate import (
    date_range_mask,
    duplicate_key_mask,
    field_discrepancy,
    null_key_mask,
    null_ratio,
    unit_sanity_mask,
    validate_ohlc,
)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_validate_ohlc_valid_bars_never_flagged(seed):
    rng = np.random.default_rng(seed)
    n = 100
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    open_ = close * (1 + rng.normal(0.0, 0.002, size=n))
    spread = np.abs(rng.normal(0.0, 0.01, size=n)) + 1e-4
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    result = validate_ohlc(pd.Series(open_), pd.Series(high), pd.Series(low), pd.Series(close))
    assert result["n_inconsistent"] == 0
    assert result["n_nonpositive"] == 0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_null_ratio_bounded_0_1(seed):
    rng = np.random.default_rng(seed)
    n = 100
    values = rng.normal(size=n)
    mask = rng.random(n) < 0.3
    series = pd.Series(np.where(mask, np.nan, values))
    r = null_ratio(series)
    assert 0.0 <= r <= 1.0
    assert r == pytest.approx(mask.mean())


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_duplicate_key_mask_never_flags_null_key_rows(seed):
    rng = np.random.default_rng(seed)
    n = 50
    a = rng.integers(0, 5, size=n).astype(float)
    a[rng.choice(n, size=5, replace=False)] = np.nan
    frame = pd.DataFrame({"a": a})
    is_null = null_key_mask(frame, ["a"])
    is_dup = duplicate_key_mask(frame, ["a"])
    assert not (is_null & is_dup).any()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_date_range_mask_within_bounds_never_flagged(seed):
    n = 50
    dates = pd.Series(pd.bdate_range("2000-01-01", periods=n))
    result = date_range_mask(
        dates, min_date=pd.Timestamp("1990-01-01"), max_date=pd.Timestamp("2030-01-01")
    )
    assert not result.any()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_unit_sanity_mask_never_flags_negative_or_zero(seed):
    rng = np.random.default_rng(seed)
    values = pd.Series(rng.uniform(-10, 10, size=100))
    result = unit_sanity_mask(values, floor=5.0)
    assert not (result & (values <= 0)).any()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_field_discrepancy_symmetric(seed):
    rng = np.random.default_rng(seed)
    a, b = float(rng.uniform(-100, 100)), float(rng.uniform(-100, 100))
    abs1, rel1, within1 = field_discrepancy(a, b, abs_tol=0.5, rel_tol=0.02)
    abs2, rel2, within2 = field_discrepancy(b, a, abs_tol=0.5, rel_tol=0.02)
    assert abs1 == pytest.approx(abs2)
    assert rel1 == pytest.approx(rel2)
    assert within1 == within2


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_field_discrepancy_zero_when_equal(seed):
    rng = np.random.default_rng(seed)
    a = float(rng.uniform(-100, 100))
    abs_diff, _rel_diff, within = field_discrepancy(a, a, abs_tol=0.0, rel_tol=0.0)
    assert abs_diff == pytest.approx(0.0, abs=1e-10)
    assert within is True
