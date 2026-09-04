from __future__ import annotations

import pandas as pd
import pytest

from quant_core.indicators.candle import (
    body_ratio,
    close_location_value,
    close_open_ratio,
    high_low_ratio,
    lower_shadow_ratio,
    upper_shadow_ratio,
)


def test_body_ratio_full_bullish_candle():
    # open==low, close==high -> body_ratio = 1
    open_ = pd.Series([10.0])
    high = pd.Series([12.0])
    low = pd.Series([10.0])
    close = pd.Series([12.0])
    result = body_ratio(open_, high, low, close)
    assert result.iloc[0] == pytest.approx(1.0)


def test_shadows_and_body_sum_to_one():
    open_ = pd.Series([10.5])
    high = pd.Series([12.0])
    low = pd.Series([9.0])
    close = pd.Series([11.0])
    body = body_ratio(open_, high, low, close)
    upper = upper_shadow_ratio(high, low, open_, close)
    lower = lower_shadow_ratio(low, high, open_, close)
    total = body.iloc[0] + upper.iloc[0] + lower.iloc[0]
    assert total == pytest.approx(1.0)


def test_close_location_value_bounded_0_1(ohlc_factory):
    df = ohlc_factory(60, seed=1)
    result = close_location_value(df["high"], df["low"], df["close"]).dropna()
    assert (result >= 0).all() and (result <= 1).all()


def test_zero_range_candle_is_nan():
    flat = pd.Series([10.0])
    result = body_ratio(flat, flat, flat, flat)
    assert result.isna().all()


def test_high_low_and_close_open_ratios():
    high = pd.Series([12.0])
    low = pd.Series([10.0])
    close = pd.Series([11.0])
    open_ = pd.Series([10.5])
    assert high_low_ratio(high, low).iloc[0] == pytest.approx(1.2)
    assert close_open_ratio(close, open_).iloc[0] == pytest.approx(11.0 / 10.5)
