"""Property tests for quant_core.timeseries.pit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.pit import (
    mask_before_disclosure,
    survivorship_summary,
    trading_days_since_first_seen,
)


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


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_trading_days_since_first_seen_always_nonnegative(seed):
    panel = _random_long_panel(seed)
    result = trading_days_since_first_seen(panel["date"], panel["symbol"])
    assert (result >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_trading_days_since_first_seen_first_appearance_is_zero(seed):
    panel = _random_long_panel(seed)
    result = trading_days_since_first_seen(panel["date"], panel["symbol"])
    panel = panel.assign(tenure=result.to_numpy())
    first_rows = panel.loc[panel.groupby("symbol")["date"].idxmin()]
    assert (first_rows["tenure"] == 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mask_before_disclosure_never_unmasks_already_nan(seed):
    rng = np.random.default_rng(seed)
    n = 30
    frame = pd.DataFrame({"factor": rng.normal(size=n)})
    frame.loc[rng.choice(n, size=5, replace=False), "factor"] = np.nan
    as_of = pd.Series(pd.bdate_range("2024-01-02", periods=n))
    disclosure_date = pd.Series(
        pd.bdate_range("2024-01-01", periods=n)
        + pd.to_timedelta(rng.integers(-5, 5, size=n), unit="D")
    )
    result = mask_before_disclosure(frame, ["factor"], as_of=as_of, disclosure_date=disclosure_date)
    original_nan = frame["factor"].isna()
    assert (result.loc[original_nan, "factor"].isna()).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mask_before_disclosure_masks_exactly_future_disclosures(seed):
    rng = np.random.default_rng(seed)
    n = 40
    frame = pd.DataFrame({"factor": rng.normal(size=n)})
    as_of = pd.Series(pd.bdate_range("2024-01-02", periods=n))
    disclosure_date = pd.Series(
        pd.bdate_range("2024-01-01", periods=n)
        + pd.to_timedelta(rng.integers(-10, 10, size=n), unit="D")
    )
    result = mask_before_disclosure(frame, ["factor"], as_of=as_of, disclosure_date=disclosure_date)
    expected_masked = (disclosure_date > as_of).to_numpy()
    actual_masked = result["factor"].isna().to_numpy()
    np.testing.assert_array_equal(actual_masked, expected_masked)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_survivorship_summary_active_plus_delisted_equals_total(seed):
    panel = _random_long_panel(seed)
    result = survivorship_summary(
        panel["date"], panel["symbol"], medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert (
        result["n_active_symbols"] + result["n_potentially_delisted"] == result["n_total_symbols"]
    )


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_survivorship_summary_risk_ordering_consistent_with_ratio(seed):
    panel = _random_long_panel(seed, drop_frac=0.3)
    result = survivorship_summary(
        panel["date"], panel["symbol"], medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    ratio = result["n_potentially_delisted"] / result["n_total_symbols"]
    if ratio > 0.10:
        assert result["risk"] == "high"
    elif ratio > 0.05:
        assert result["risk"] == "medium"
    else:
        assert result["risk"] == "low"
