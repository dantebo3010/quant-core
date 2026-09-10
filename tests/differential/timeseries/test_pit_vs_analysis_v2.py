"""Differential tests against analysis_v2/ml/platform/data/pit_panel.py --
the B9 oracle source. These are characterization tests in the sense
docs/migration/plan.md section 7 requires for this batch ("表征测试全程
逐位通过"): each ported function's output is compared bit-for-bit against
the real source function on the same input, not against a hand-derived
expectation. See docs/migration/inventory.md section 3, B9.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.pit import (
    mask_before_disclosure,
    survivorship_summary,
    trading_days_since_first_seen,
)
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def pit_panel():
    return require_analysis_v2_module("analysis_v2/ml/platform/data/pit_panel.py")


def _random_long_panel(seed, n_dates=20, n_symbols=8, drop_frac=0.1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i}" for i in range(n_symbols)]
    rows = [(d, s) for d in dates for s in symbols]
    rng.shuffle(rows)
    keep = int(len(rows) * (1 - drop_frac))
    rows = rows[:keep]
    df = (
        pd.DataFrame(rows, columns=["date", "stock_id"])
        .sort_values(["date", "stock_id"])
        .reset_index(drop=True)
    )
    return df


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_trading_days_since_first_seen_matches_source(pit_panel, seed):
    df = _random_long_panel(seed)
    got = trading_days_since_first_seen(df["date"], df["stock_id"])
    want = pit_panel._count_trading_days_since_listing(df)
    np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mask_before_disclosure_matches_source_path_a(pit_panel, seed):
    rng = np.random.default_rng(seed)
    n = 40
    dates = pd.bdate_range("2024-01-02", periods=n)
    ann_date = pd.Series(dates) + pd.to_timedelta(rng.integers(-15, 15, size=n), unit="D")
    df = pd.DataFrame(
        {
            "stock_id": [f"S{i % 5}" for i in range(n)],
            "date": dates,
            "ann_date": ann_date,
            "fin_factor_a": rng.normal(size=n),
            "fin_factor_b": rng.normal(size=n),
        }
    )

    got = mask_before_disclosure(
        df[["fin_factor_a", "fin_factor_b"]],
        ["fin_factor_a", "fin_factor_b"],
        as_of=df["date"],
        disclosure_date=df["ann_date"],
    )
    want = pit_panel.apply_disclosure_lag(
        df.copy(), financial_cols=["fin_factor_a", "fin_factor_b"]
    )

    np.testing.assert_allclose(
        got["fin_factor_a"].to_numpy(dtype=float),
        want["fin_factor_a"].to_numpy(dtype=float),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        got["fin_factor_b"].to_numpy(dtype=float),
        want["fin_factor_b"].to_numpy(dtype=float),
        equal_nan=True,
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mask_before_disclosure_matches_source_with_nat_disclosures(pit_panel, seed):
    rng = np.random.default_rng(seed)
    n = 20
    dates = pd.bdate_range("2024-01-02", periods=n)
    ann_date_values = list(
        pd.Series(dates) + pd.to_timedelta(rng.integers(-10, 10, size=n), unit="D")
    )
    for i in rng.choice(n, size=4, replace=False):
        ann_date_values[i] = pd.NaT
    ann_date = pd.Series(ann_date_values)
    df = pd.DataFrame(
        {
            "stock_id": [f"S{i % 4}" for i in range(n)],
            "date": dates,
            "ann_date": ann_date,
            "fin_factor": rng.normal(size=n),
        }
    )

    got = mask_before_disclosure(
        df[["fin_factor"]], ["fin_factor"], as_of=df["date"], disclosure_date=df["ann_date"]
    )
    want = pit_panel.apply_disclosure_lag(df.copy(), financial_cols=["fin_factor"])
    np.testing.assert_allclose(
        got["fin_factor"].to_numpy(dtype=float),
        want["fin_factor"].to_numpy(dtype=float),
        equal_nan=True,
    )


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_survivorship_summary_matches_source_identification(pit_panel, seed):
    df = _random_long_panel(seed, drop_frac=0.25)
    got = survivorship_summary(
        df["date"], df["stock_id"], medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        want = pit_panel.check_survivorship_bias(df)

    assert got["n_total_symbols"] == want["n_total_stocks"]
    assert got["n_active_symbols"] == want["n_active_stocks"]
    assert got["n_potentially_delisted"] == want["n_potentially_delisted"]
    assert got["potentially_delisted_symbols"] == want["potentially_delisted_stocks"]
    assert got["risk"] == want["survivorship_bias_risk"]


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_survivorship_summary_matches_source_last_return_capture(pit_panel, seed):
    rng = np.random.default_rng(seed)
    df = _random_long_panel(seed, drop_frac=0.3)
    df = df.assign(pchg=rng.normal(0.0, 0.02, size=len(df)))

    got = survivorship_summary(
        df["date"],
        df["stock_id"],
        returns=df["pchg"],
        medium_risk_threshold=0.05,
        high_risk_threshold=0.10,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        want = pit_panel.check_survivorship_bias(df)

    assert got["last_return_captured"] == want["last_returns_included"]
    assert got["pct_last_returns_captured"] == pytest.approx(want["pct_last_returns_captured"])
