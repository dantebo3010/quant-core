from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.channel import (
    boll,
    boll_width,
    breakout_strength,
    distance_to_high,
    distance_to_low,
    hhv,
    highest,
    llv,
    lowest,
    percentile_rank,
)


def test_highest_hand_computed():
    s = pd.Series([1.0, 5.0, 3.0, 2.0])
    result = highest(s, window=2)
    np.testing.assert_allclose(result.dropna().to_numpy(), [5.0, 5.0, 3.0])


def test_lowest_hand_computed():
    s = pd.Series([1.0, 5.0, 3.0, 2.0])
    result = lowest(s, window=2)
    np.testing.assert_allclose(result.dropna().to_numpy(), [1.0, 3.0, 2.0])


def test_highest_rejects_window_below_one():
    with pytest.raises(ValueError):
        highest(pd.Series([1.0]), window=0)


def test_hhv_llv_alias_highest_lowest():
    s = pd.Series([1.0, 5.0, 3.0, 2.0])
    pd.testing.assert_series_equal(hhv(s, window=2), highest(s, window=2))
    pd.testing.assert_series_equal(llv(s, window=2), lowest(s, window=2))


def test_boll_upper_ge_mid_ge_lower(series_factory):
    s = series_factory(60, seed=1)
    upper, mid, lower = boll(s, window=20)
    valid = mid.dropna().index
    assert (upper.loc[valid] >= mid.loc[valid]).all()
    assert (mid.loc[valid] >= lower.loc[valid]).all()


def test_boll_width_nonnegative(series_factory):
    s = series_factory(60, seed=1)
    width = boll_width(s, window=20).dropna()
    assert (width >= 0).all()


def test_percentile_rank_bounded_0_100(series_factory):
    s = series_factory(60, seed=2)
    result = percentile_rank(s, window=20).dropna()
    assert (result >= 0).all() and (result <= 100).all()


def test_distance_to_high_is_zero_at_new_high():
    s = pd.Series([1.0, 2.0, 3.0, 10.0])
    result = distance_to_high(s, window=4)
    assert result.iloc[-1] == pytest.approx(0.0)


def test_distance_to_low_is_zero_at_new_low():
    s = pd.Series([10.0, 5.0, 3.0, 1.0])
    result = distance_to_low(s, window=4)
    assert result.iloc[-1] == pytest.approx(0.0)


def test_breakout_strength_rejects_window_below_two():
    with pytest.raises(ValueError):
        breakout_strength(pd.Series([1.0, 2.0]), window=1)


def test_channel_functions_do_not_mutate_input(series_factory):
    s = series_factory(60, seed=3)
    before = s.copy()
    boll(s)
    percentile_rank(s)
    breakout_strength(s)
    pd.testing.assert_series_equal(s, before)
