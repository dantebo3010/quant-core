"""Regression fixtures for the qlib-compatible rolling primitives.

The simple ones (mean/std/sum/max/min/quantile/rank) are direct,
unambiguous translations of ``qlib.data.ops.Rolling._load_internal``
(``series.rolling(N, min_periods=1)``) -- there is nothing to reverse
engineer, the values pinned here are just a sanity check against the same
pandas call made directly. ``qlib_ols_slope``/``qlib_ols_rsquare``/
``qlib_ols_resi`` are pinned to real qlib's own compiled
``rolling_slope``/``rolling_rsquare``/``rolling_resi`` (qlib==0.9.7),
captured directly since their Cython source is unavailable to read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.indicators.qlib_compat import (
    qlib_idxmax,
    qlib_idxmin,
    qlib_mean,
    qlib_ols_resi,
    qlib_ols_rsquare,
    qlib_ols_slope,
    qlib_rank_pct,
    qlib_std,
)

_A = [1.0, 3.0, 2.0, 2.0, 5.0, 4.0, 4.0, 6.0, 3.0, 7.0]

# qlib.data.ops.rolling_slope(np.array(_A), 4)
_QLIB_SLOPE_4 = [np.nan, 2.0, 0.5, 0.2, 0.6, 0.9, 0.5, 0.3, -0.1, 0.6]
# qlib.data.ops.rolling_rsquare(np.array(_A), 4)
_QLIB_RSQUARE_4 = [
    np.nan,
    1.0,
    0.25,
    0.1,
    0.29999999999999993,
    0.6000000000000001,
    0.26315789473684215,
    0.16363636363636364,
    0.010526315789473684,
    0.18,
]
# qlib.data.ops.rolling_resi(np.array(_A), 4)
_QLIB_RESI_4 = [
    np.nan,
    0.0,
    -0.5,
    -0.2999999999999998,
    1.1,
    -0.5999999999999996,
    -0.5,
    0.7999999999999998,
    -1.0999999999999996,
    1.0999999999999996,
]


def test_qlib_ols_slope_matches_real_qlib():
    result = qlib_ols_slope(pd.Series(_A), window=4)
    np.testing.assert_allclose(result.to_numpy(), _QLIB_SLOPE_4, equal_nan=True)


def test_qlib_ols_rsquare_matches_real_qlib():
    result = qlib_ols_rsquare(pd.Series(_A), window=4)
    np.testing.assert_allclose(result.to_numpy(), _QLIB_RSQUARE_4, equal_nan=True)


def test_qlib_ols_resi_matches_real_qlib():
    result = qlib_ols_resi(pd.Series(_A), window=4)
    np.testing.assert_allclose(result.to_numpy(), _QLIB_RESI_4, equal_nan=True, atol=1e-9)


def test_loose_warmup_primitives_have_min_periods_one():
    s = pd.Series(_A)
    assert qlib_mean(s, window=4).notna().all()
    assert qlib_std(s, window=4).iloc[0] != qlib_std(s, window=4).iloc[0]  # NaN (needs 2 points)
    assert qlib_std(s, window=4).iloc[1:].notna().all()


def test_qlib_idxmax_idxmin_are_one_indexed():
    s = pd.Series([1.0, 5.0, 3.0, 2.0])
    # window=4: whole series is the window; max at position1 (0-indexed) -> 2
    assert qlib_idxmax(s, window=4).iloc[-1] == 2.0
    # min (1.0) is at position0 (0-indexed) -> 1
    assert qlib_idxmin(s, window=4).iloc[-1] == 1.0


def test_qlib_rank_pct_matches_pandas_rolling_rank():
    s = pd.Series(_A)
    expected = s.rolling(4, min_periods=1).rank(pct=True)
    pd.testing.assert_series_equal(qlib_rank_pct(s, window=4), expected)


def test_qlib_functions_are_axis_polymorphic():
    s = pd.Series(_A)
    panel = pd.DataFrame({"AAA": s, "BBB": s * 2.0})
    np.testing.assert_allclose(
        qlib_ols_slope(panel, window=4)["AAA"].to_numpy(),
        qlib_ols_slope(s, window=4).to_numpy(),
        equal_nan=True,
    )
