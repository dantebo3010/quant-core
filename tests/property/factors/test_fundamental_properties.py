"""Property tests for quant_core.factors.fundamental, including the
axis-polymorphism invariant (f(panel)[col] == f(panel[col]), decision D1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.fundamental import (
    cumulative_to_quarterly,
    trailing_twelve_months,
    year_over_year,
)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cumulative_to_quarterly_roundtrip(quarterly_panel_factory, seed):
    """The defining property: de-cumulating a series built by
    accumulating discrete values must recover those discrete values
    exactly, for every symbol and every year."""
    discrete, cumulative, is_q1 = quarterly_panel_factory(5, 4, seed=seed)
    result = cumulative_to_quarterly(cumulative, is_period_start=is_q1)
    np.testing.assert_allclose(result.to_numpy(), discrete.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_trailing_twelve_months_never_negative_for_positive_input(quarterly_panel_factory, seed):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(4, 3, seed=seed)
    result = trailing_twelve_months(discrete).dropna()
    assert (result >= 0).all().all()


def _assert_matches(panel_col: pd.Series, series_result: pd.Series) -> None:
    a, b = panel_col.to_numpy(dtype=float), series_result.to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2])
def test_cumulative_to_quarterly_column_independent(quarterly_panel_factory, seed):
    _discrete, cumulative, is_q1 = quarterly_panel_factory(4, 3, seed=seed)
    panel_result = cumulative_to_quarterly(cumulative, is_period_start=is_q1)
    for col in cumulative.columns:
        series_result = cumulative_to_quarterly(cumulative[col], is_period_start=is_q1[col])
        _assert_matches(panel_result[col], series_result)


@pytest.mark.parametrize("seed", [1, 2])
def test_trailing_twelve_months_column_independent(quarterly_panel_factory, seed):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(4, 3, seed=seed)
    panel_result = trailing_twelve_months(discrete)
    for col in discrete.columns:
        _assert_matches(panel_result[col], trailing_twelve_months(discrete[col]))


@pytest.mark.parametrize("seed", [1, 2])
def test_year_over_year_column_independent(quarterly_panel_factory, seed):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(4, 3, seed=seed)
    panel_result = year_over_year(discrete, periods_per_year=4)
    for col in discrete.columns:
        _assert_matches(panel_result[col], year_over_year(discrete[col], periods_per_year=4))
