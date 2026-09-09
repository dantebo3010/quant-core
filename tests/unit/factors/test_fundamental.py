from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.exceptions import AlignmentError
from quant_core.factors.fundamental import (
    cumulative_to_quarterly,
    trailing_twelve_months,
    year_over_year,
)


def test_cumulative_to_quarterly_hand_computed():
    # Q1=5 (standalone), Q2=5+8=13 (cumulative), Q3=13+3=16, Q4(new year)=4
    cumulative = pd.Series([5.0, 13.0, 16.0, 4.0])
    is_q1 = pd.Series([True, False, False, True])
    result = cumulative_to_quarterly(cumulative, is_period_start=is_q1)
    np.testing.assert_allclose(result.to_numpy(), [5.0, 8.0, 3.0, 4.0])


def test_cumulative_to_quarterly_recovers_discrete_roundtrip(quarterly_panel_factory):
    discrete, cumulative, is_q1 = quarterly_panel_factory(4, 3, seed=1)
    result = cumulative_to_quarterly(cumulative, is_period_start=is_q1)
    np.testing.assert_allclose(result.to_numpy(), discrete.to_numpy(), equal_nan=True)


def test_cumulative_to_quarterly_rejects_misaligned():
    cumulative = pd.Series([1.0, 2.0], index=[0, 1])
    is_q1 = pd.Series([True, False], index=[1, 2])
    with pytest.raises(AlignmentError):
        cumulative_to_quarterly(cumulative, is_period_start=is_q1)


def test_trailing_twelve_months_strict_warmup():
    quarterly = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = trailing_twelve_months(quarterly)
    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == pytest.approx(10.0)
    assert result.iloc[4] == pytest.approx(14.0)


def test_trailing_twelve_months_matches_discrete_sum(quarterly_panel_factory):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(3, 2, seed=2)
    result = trailing_twelve_months(discrete)
    expected = discrete.rolling(4, min_periods=4).sum()
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_year_over_year_hand_computed():
    # quarterly data, periods_per_year=4
    values = pd.Series([10.0, 11.0, 12.0, 13.0, 15.0, 16.5, 18.0, 19.5])
    result = year_over_year(values, periods_per_year=4)
    # idx4: (15-10)/10 = 0.5
    assert result.iloc[4] == pytest.approx(0.5)


def test_year_over_year_zero_denominator_nan_default():
    values = pd.Series([0.0, 1.0, 2.0, 3.0, 5.0])
    result = year_over_year(values, periods_per_year=4)
    assert pd.isna(result.iloc[4])


def test_year_over_year_zero_denominator_raise():
    values = pd.Series([0.0, 1.0, 2.0, 3.0, 5.0])
    with pytest.raises(ValueError):
        year_over_year(values, periods_per_year=4, zero_denominator="raise")


def test_year_over_year_zero_denominator_zero_policy():
    values = pd.Series([0.0, 1.0, 2.0, 3.0, 5.0])
    result = year_over_year(values, periods_per_year=4, zero_denominator="zero")
    assert result.iloc[4] == pytest.approx(0.0)


def test_fundamental_functions_do_not_mutate_input(quarterly_panel_factory):
    discrete, cumulative, is_q1 = quarterly_panel_factory(3, 2, seed=3)
    before_cum, before_q1, before_discrete = cumulative.copy(), is_q1.copy(), discrete.copy()
    cumulative_to_quarterly(cumulative, is_period_start=is_q1)
    trailing_twelve_months(discrete)
    year_over_year(discrete, periods_per_year=4)
    pd.testing.assert_frame_equal(cumulative, before_cum)
    pd.testing.assert_frame_equal(is_q1, before_q1)
    pd.testing.assert_frame_equal(discrete, before_discrete)
