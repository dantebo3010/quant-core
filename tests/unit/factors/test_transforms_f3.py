"""Unit tests for the F3 additions to quant_core.factors.transforms:
decay_linear, ts_product, ts_av_diff, quantile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.transforms import decay_linear, quantile, ts_av_diff, ts_product


def test_decay_linear_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0])
    result = decay_linear(s, window=3)
    # weights [1,2,3]: (1*1 + 2*2 + 3*3) / 6 = 14/6
    assert result.iloc[-1] == pytest.approx(14.0 / 6.0)


def test_decay_linear_rejects_bad_window():
    s = pd.Series([1.0])
    with pytest.raises(ValueError):
        decay_linear(s, window=0)


def test_ts_product_hand_computed():
    s = pd.Series([2.0, 3.0, 4.0])
    result = ts_product(s, window=2)
    np.testing.assert_allclose(result.to_numpy(), [2.0, 6.0, 12.0])


def test_ts_av_diff_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0])
    result = ts_av_diff(s, window=3)
    # window=1 min_periods=1: mean of [1] = 1, diff = 0
    assert result.iloc[0] == pytest.approx(0.0)
    # window ending idx2: mean([1,2,3])=2, diff = 3-2 = 1
    assert result.iloc[2] == pytest.approx(1.0)


def test_quantile_no_window_is_whole_series_constant():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = quantile(s, q=0.5)
    assert (result == s.quantile(0.5)).all()


def test_quantile_no_window_panel_is_per_column_constant():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]})
    result = quantile(df, q=0.5)
    assert (result["a"] == df["a"].quantile(0.5)).all()
    assert (result["b"] == df["b"].quantile(0.5)).all()


def test_quantile_rolling_matches_pandas():
    s = pd.Series([5.0, 1.0, 9.0, 2.0, 7.0])
    result = quantile(s, q=0.5, window=3)
    expected = s.rolling(3, min_periods=1).quantile(0.5)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_quantile_rejects_bad_window():
    s = pd.Series([1.0])
    with pytest.raises(ValueError):
        quantile(s, q=0.5, window=0)


def test_f3_transforms_do_not_mutate_input(ohlc_factory):
    df = ohlc_factory(30, seed=1)
    before = df["close"].copy()
    decay_linear(df["close"], window=5)
    ts_product(df["close"], window=5)
    ts_av_diff(df["close"], window=5)
    quantile(df["close"], q=0.5, window=5)
    pd.testing.assert_series_equal(df["close"], before)
