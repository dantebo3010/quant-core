"""Axis-polymorphism (f(panel)[col] == f(panel[col]), decision D1) for the
F3 additions to quant_core.factors: transforms.{decay_linear, ts_product,
ts_av_diff, quantile} and combine.{vec_avg, vec_sum, vec_min, vec_max}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.combine import vec_avg, vec_max, vec_min, vec_sum
from quant_core.factors.transforms import decay_linear, quantile, ts_av_diff, ts_product


def _assert_matches(panel_col: pd.Series, series_result: pd.Series) -> None:
    a, b = panel_col.to_numpy(dtype=float), series_result.to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2])
def test_decay_linear_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = decay_linear(close, window=6)
    for col in close.columns:
        _assert_matches(panel_result[col], decay_linear(close[col], window=6))


@pytest.mark.parametrize("seed", [1, 2])
def test_ts_product_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = ts_product(close, window=4)
    for col in close.columns:
        _assert_matches(panel_result[col], ts_product(close[col], window=4))


@pytest.mark.parametrize("seed", [1, 2])
def test_ts_av_diff_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = ts_av_diff(close, window=6)
    for col in close.columns:
        _assert_matches(panel_result[col], ts_av_diff(close[col], window=6))


@pytest.mark.parametrize("seed", [1, 2])
def test_quantile_rolling_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = quantile(close, q=0.3, window=8)
    for col in close.columns:
        _assert_matches(panel_result[col], quantile(close[col], q=0.3, window=8))


@pytest.mark.parametrize("seed", [1, 2])
def test_quantile_whole_series_column_independent(panel_ohlc_factory, seed):
    close = panel_ohlc_factory(40, 3, seed=seed)["close"]
    panel_result = quantile(close, q=0.3)
    for col in close.columns:
        _assert_matches(panel_result[col], quantile(close[col], q=0.3))


@pytest.mark.parametrize("seed", [1, 2])
def test_vec_functions_column_independent(panel_ohlc_factory, seed):
    panels = panel_ohlc_factory(40, 3, seed=seed)
    a, b, c = panels["close"], panels["open"], panels["volume"]
    for fn in (vec_avg, vec_sum, vec_min, vec_max):
        panel_result = fn(a, b, c)
        for col in a.columns:
            _assert_matches(panel_result[col], fn(a[col], b[col], c[col]))
