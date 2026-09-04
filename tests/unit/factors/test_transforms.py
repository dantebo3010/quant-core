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
    ts_regression,
)


def test_normalize_sums_to_one_in_abs():
    s = pd.Series([1.0, -2.0, 3.0])
    result = normalize(s)
    assert result.abs().sum() == pytest.approx(1.0, rel=1e-6)


def test_pasteurize_clips_extremes():
    s = pd.Series(np.arange(100, dtype=float))
    result = pasteurize(s, lower_q=0.05, upper_q=0.95)
    assert result.min() > 0.0
    assert result.max() < 99.0


def test_bucket_bounded_0_to_n_minus_1():
    s = pd.Series(np.arange(20, dtype=float))
    result = bucket(s, n_buckets=4)
    assert result.min() >= 0
    assert result.max() <= 3


def test_bucket_monotonic_with_value():
    s = pd.Series([5.0, 1.0, 3.0, 2.0, 4.0])
    result = bucket(s, n_buckets=5)
    order = s.rank()
    # bucket should be non-decreasing in rank order
    combined = pd.DataFrame({"rank": order, "bucket": result}).sort_values("rank")
    assert (combined["bucket"].diff().dropna() >= 0).all()


def test_days_from_last_change_hand_computed():
    s = pd.Series([1.0, 1.0, 2.0, 2.0, 2.0])
    result = days_from_last_change(s)
    np.testing.assert_allclose(result.to_numpy(), [0.0, 1.0, 0.0, 1.0, 2.0])


def test_last_diff_value_hand_computed():
    s = pd.Series([1.0, 1.0, 2.0])
    result = last_diff_value(s, window=3)
    assert result.iloc[-1] == pytest.approx(1.0)


def test_last_diff_value_no_prior_diff_is_nan():
    s = pd.Series([5.0, 5.0, 5.0])
    result = last_diff_value(s, window=3)
    assert pd.isna(result.iloc[-1])


def test_humpdecay_limits_change():
    s = pd.Series([0.0, 1.0, -1.0])
    result = humpdecay(s, hump=0.1)
    diffs = result.diff().dropna().abs()
    assert (diffs <= 0.1 + 1e-9).all()


def test_humpdecay_starts_at_original_value():
    s = pd.Series([5.0, 5.1, 5.2])
    result = humpdecay(s, hump=0.5)
    assert result.iloc[0] == pytest.approx(5.0)


def test_ts_backfill_fills_from_recent_valid():
    s = pd.Series([1.0, np.nan, np.nan, 4.0])
    result = ts_backfill(s, window=3)
    assert result.iloc[1] == pytest.approx(1.0)
    assert result.iloc[2] == pytest.approx(1.0)


def test_ts_ir_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    result = ts_ir(s, window=4)
    m = s.rolling(4).mean().iloc[-1]
    sd = s.rolling(4).std().iloc[-1]
    assert result.iloc[-1] == pytest.approx(m / (sd + 1e-10))


def test_ts_regression_slope_of_linear_relationship():
    x = pd.Series(np.arange(20, dtype=float))
    y = 2.0 * x + 1.0
    result = ts_regression(y, x, window=10, rettype=1)
    np.testing.assert_allclose(result.dropna().to_numpy(), 2.0, atol=1e-8)


def test_ts_regression_requires_rettype():
    x = pd.Series(np.arange(10, dtype=float))
    with pytest.raises(TypeError):
        ts_regression(x, x, window=5)


def test_ts_regression_unknown_rettype_raises():
    x = pd.Series(np.arange(10, dtype=float))
    with pytest.raises(ValueError):
        ts_regression(x, x, window=5, rettype=99)


def test_transforms_do_not_mutate_input(series_factory):
    s = series_factory(30, seed=1)
    before = s.copy()
    normalize(s)
    pasteurize(s)
    bucket(s, n_buckets=3)
    days_from_last_change(s)
    ts_ir(s, window=5)
    pd.testing.assert_series_equal(s, before)
