"""Property tests for quant_core.indicators.ts_ops."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_core.indicators.ts_ops import bars_since, ts_all, ts_any, ts_rank


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ts_rank_bounded_0_1(series_factory, seed):
    s = series_factory(80, seed=seed)
    result = ts_rank(s, window=15).dropna()
    assert (result >= 0).all() and (result <= 1).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bars_since_never_negative(series_factory, seed):
    cond = series_factory(60, seed=seed) > 0
    result = bars_since(cond)
    assert (result >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ts_all_implies_ts_any_when_defined(series_factory, seed):
    cond = series_factory(60, seed=seed) > 0
    all_result = ts_all(cond, window=10)
    any_result = ts_any(cond, window=10)
    both_defined = all_result.notna() & any_result.notna()
    # wherever ts_all is True, ts_any must also be True
    assert ((all_result[both_defined] <= any_result[both_defined]) | ~both_defined).all()


def test_bars_since_zero_when_condition_currently_true():
    cond = pd.Series([False, False, True])
    assert bars_since(cond).iloc[-1] == 0
