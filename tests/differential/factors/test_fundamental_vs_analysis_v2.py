"""Differential tests against analysis_v2/core/utils.py's calc_ttm (which
bundles de-cumulation + trailing-4-quarter-sum in one function, deriving
"is Q1" from the report date's calendar month) and safe_divide-based
_calc_yoy_growth (analysis_v2/factors/financials/_utils.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.factors.fundamental import (
    cumulative_to_quarterly,
    trailing_twelve_months,
    year_over_year,
)
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def core_utils():
    return require_analysis_v2_dotted("analysis_v2.core.utils")


def test_cumulative_to_quarterly_then_ttm_matches_legacy_calc_ttm(
    core_utils, quarterly_panel_factory
):
    """calc_ttm's own pipeline is de-cumulate-then-sum-last-4; check the
    composition of our two separate primitives against its single-shot
    result, one symbol at a time (calc_ttm is Series-only)."""
    _discrete, cumulative, is_q1 = quarterly_panel_factory(5, 3, seed=1)
    for col in cumulative.columns:
        quarterly = cumulative_to_quarterly(cumulative[col], is_period_start=is_q1[col])
        ours = trailing_twelve_months(quarterly)
        theirs = core_utils.calc_ttm(cumulative[col])
        np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True)


def test_year_over_year_matches_legacy_safe_divide(core_utils, quarterly_panel_factory):
    discrete, _cumulative, _is_q1 = quarterly_panel_factory(5, 3, seed=2)
    for col in discrete.columns:
        s = discrete[col]
        ours = year_over_year(s, periods_per_year=4)
        theirs = core_utils.safe_divide(s - s.shift(4), s.shift(4).abs())
        np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True)
