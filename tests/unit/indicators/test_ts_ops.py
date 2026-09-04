from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.ts_ops import (
    bars_since,
    bars_since_count,
    cross,
    ref,
    ts_all,
    ts_any,
    ts_count,
    ts_diff,
    ts_rank,
    ts_slope,
    ts_std,
    ts_sum,
)


def test_ref_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0])
    result = ref(s, periods=1)
    np.testing.assert_allclose(result.dropna().to_numpy(), [1.0, 2.0])


def test_ref_rejects_negative_periods():
    with pytest.raises(ValueError):
        ref(pd.Series([1.0]), periods=-1)


def test_ts_diff_hand_computed():
    s = pd.Series([1.0, 3.0, 6.0])
    result = ts_diff(s, periods=1)
    np.testing.assert_allclose(result.dropna().to_numpy(), [2.0, 3.0])


def test_ts_sum_strict_warmup():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    result = ts_sum(s, window=3)
    assert pd.isna(result.iloc[0]) and pd.isna(result.iloc[1])
    assert result.iloc[2] == pytest.approx(6.0)


def test_ts_sum_loose_warmup_override():
    s = pd.Series([1.0, 2.0, 3.0])
    result = ts_sum(s, window=3, min_periods=1)
    assert result.iloc[0] == pytest.approx(1.0)


def test_ts_std_ddof():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    r0 = ts_std(s, window=4, ddof=0)
    r1 = ts_std(s, window=4, ddof=1)
    assert r0.iloc[-1] != pytest.approx(r1.iloc[-1])


def test_ts_slope_linear_series():
    s = pd.Series(np.arange(10, dtype=float))
    result = ts_slope(s, window=5)
    np.testing.assert_allclose(result.dropna().to_numpy(), 1.0, atol=1e-10)


def test_ts_slope_flat_series_is_zero():
    s = pd.Series([5.0] * 10)
    result = ts_slope(s, window=5)
    np.testing.assert_allclose(result.dropna().to_numpy(), 0.0, atol=1e-10)


def test_ts_rank_bounded_0_1(series_factory):
    s = series_factory(60, seed=1)
    result = ts_rank(s, window=10).dropna()
    assert (result >= 0).all() and (result <= 1).all()


def test_ts_rank_max_value_is_one():
    s = pd.Series([1.0, 2.0, 3.0, 100.0])
    result = ts_rank(s, window=4)
    assert result.iloc[-1] == pytest.approx(1.0)


def test_ts_count_hand_computed():
    cond = pd.Series([True, False, True, True])
    result = ts_count(cond, window=2)
    np.testing.assert_allclose(result.to_numpy(), [1.0, 1.0, 1.0, 2.0])


def test_ts_all_excludes_nan():
    cond = pd.Series([True, np.nan, True])
    result = ts_all(cond, window=3)
    assert result.iloc[-1] == pytest.approx(1.0)


def test_ts_all_false_when_one_false():
    cond = pd.Series([True, False, True])
    result = ts_all(cond, window=3)
    assert result.iloc[-1] == pytest.approx(0.0)


def test_ts_any_true_when_one_true():
    cond = pd.Series([False, False, True])
    result = ts_any(cond, window=3)
    assert result.iloc[-1] == pytest.approx(1.0)


def test_bars_since_hand_computed():
    cond = pd.Series([False, True, False, False])
    result = bars_since(cond)
    np.testing.assert_array_equal(result.to_numpy(), [4, 0, 1, 2])


def test_bars_since_nan_treated_as_false():
    cond = pd.Series([True, np.nan, False])
    result = bars_since(cond)
    # NaN at index1 treated as False -> bars_since counts from index0's True
    assert result.iloc[1] == 1
    assert result.iloc[2] == 2


def test_bars_since_count_hand_computed():
    cond = pd.Series([True, True, False, True, True, True])
    result = bars_since_count(cond)
    np.testing.assert_array_equal(result.to_numpy(), [1, 2, 0, 1, 2, 3])


def test_bars_since_count_nan_resets():
    cond = pd.Series([True, True, np.nan, True])
    result = bars_since_count(cond)
    np.testing.assert_array_equal(result.to_numpy(), [1, 2, 0, 1])


def test_cross_detects_upward_crossing():
    x = pd.Series([1.0, 2.0, 3.0])
    y = pd.Series([2.0, 2.0, 2.0])
    result = cross(x, y)
    assert not result.iloc[0]
    assert not result.iloc[1]
    assert result.iloc[2]


def test_cross_false_when_no_prior_state():
    x = pd.Series([5.0])
    y = pd.Series([1.0])
    result = cross(x, y)
    assert not result.iloc[0]


def test_ts_ops_do_not_mutate_input(series_factory):
    s = series_factory(30, seed=1)
    before = s.copy()
    ref(s, periods=1)
    ts_sum(s, window=5)
    ts_slope(s, window=5)
    ts_rank(s, window=5)
    pd.testing.assert_series_equal(s, before)
