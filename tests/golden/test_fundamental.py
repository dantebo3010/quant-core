"""Golden anchors for quant_core.factors.fundamental."""

from __future__ import annotations

from quant_core.factors.fundamental import (
    cumulative_to_quarterly,
    trailing_twelve_months,
    year_over_year,
)
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_cumulative_to_quarterly(quarterly_panel_factory):
    _discrete, cumulative, is_q1 = quarterly_panel_factory(5, 4, seed=301)
    result = cumulative_to_quarterly(cumulative, is_period_start=is_q1)
    assert_golden("factors.cumulative_to_quarterly", {"seed": 301}, result, rtol=RTOL, atol=ATOL)


def test_golden_trailing_twelve_months(quarterly_panel_factory):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(5, 4, seed=302)
    result = trailing_twelve_months(discrete)
    assert_golden("factors.trailing_twelve_months", {"seed": 302}, result, rtol=RTOL, atol=ATOL)


def test_golden_year_over_year(quarterly_panel_factory):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(5, 4, seed=303)
    result = year_over_year(discrete, periods_per_year=4)
    assert_golden("factors.year_over_year", {"seed": 303}, result, rtol=RTOL, atol=ATOL)
