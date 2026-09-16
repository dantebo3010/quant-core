"""Axis-polymorphism (f(panel)[col] == f(panel[col]), decision D1) for the
F4 promotions to quant_core.factors.transforms: ts_skewness, ts_kurtosis,
ts_ir, ts_backfill, normalize, pasteurize, bucket, days_from_last_change,
last_diff_value, humpdecay -- these predated D1 as Series-only (gated by
require_series) and are widened to Panel here, same technique as F3's
decay_linear/ts_product/ts_av_diff/quantile in
test_f3_axis_polymorphism.py. ``ts_regression`` stays Series-only (see
transforms.py's module docstring) and is intentionally not covered here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.transforms import (
    bucket,
    days_from_last_change,
    humpdecay,
    last_diff_value,
    normalize,
    pasteurize,
    ts_backfill,
    ts_ir,
    ts_kurtosis,
    ts_skewness,
)


def _assert_matches(panel_col: pd.Series, series_result: pd.Series) -> None:
    a, b = panel_col.to_numpy(dtype=float), series_result.to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2])
def test_ts_skewness_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = ts_skewness(close, window=10)
    for col in close.columns:
        _assert_matches(panel_result[col], ts_skewness(close[col], window=10))


@pytest.mark.parametrize("seed", [1, 2])
def test_ts_kurtosis_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = ts_kurtosis(close, window=10)
    for col in close.columns:
        _assert_matches(panel_result[col], ts_kurtosis(close[col], window=10))


@pytest.mark.parametrize("seed", [1, 2])
def test_ts_ir_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = ts_ir(close, window=8)
    for col in close.columns:
        _assert_matches(panel_result[col], ts_ir(close[col], window=8))


@pytest.mark.parametrize("seed", [1, 2])
def test_ts_backfill_column_independent(panel_factory, seed):
    panel = panel_factory(40, 3, seed=seed, holes=True)
    panel_result = ts_backfill(panel, window=5)
    for col in panel.columns:
        _assert_matches(panel_result[col], ts_backfill(panel[col], window=5))


@pytest.mark.parametrize("seed", [1, 2])
def test_normalize_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = normalize(close)
    for col in close.columns:
        _assert_matches(panel_result[col], normalize(close[col]))


@pytest.mark.parametrize("seed", [1, 2])
def test_pasteurize_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = pasteurize(close)
    for col in close.columns:
        _assert_matches(panel_result[col], pasteurize(close[col]))


@pytest.mark.parametrize("seed", [1, 2])
def test_bucket_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = bucket(close, n_buckets=4)
    for col in close.columns:
        _assert_matches(panel_result[col], bucket(close[col], n_buckets=4))


@pytest.mark.parametrize("seed", [1, 2])
def test_days_from_last_change_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = days_from_last_change(close)
    for col in close.columns:
        _assert_matches(panel_result[col], days_from_last_change(close[col]))


@pytest.mark.parametrize("seed", [1, 2])
def test_last_diff_value_column_independent(panel_factory, seed):
    panel = panel_factory(40, 3, seed=seed, holes=True)
    panel_result = last_diff_value(panel, window=6)
    for col in panel.columns:
        _assert_matches(panel_result[col], last_diff_value(panel[col], window=6))


@pytest.mark.parametrize("seed", [1, 2])
def test_humpdecay_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = humpdecay(close, hump=0.02)
    for col in close.columns:
        _assert_matches(panel_result[col], humpdecay(close[col], hump=0.02))
