"""Report-period arithmetic for financial-statement panels: de-cumulating
a within-fiscal-year cumulative series, trailing-twelve-months, and
year-over-year growth.

See docs/migration/factor-core-plan.md batch F4 and section 3.3's
determinstic/semantic split: **the arithmetic here is determinstic** (given
which rows start a new cumulative cycle, or how many periods make a year,
the computation has one answer) but **which rows those are is a business
decision** this module does not make. ``cumulative_to_quarterly`` takes an
explicit ``is_period_start`` mask rather than inferring "Q1" from a
calendar month, unlike its source (``analysis_v2/core/utils.py::calc_ttm``,
which hardcodes ``index.month == 3``) -- that hardcoding is exactly the
kind of field/calendar semantics ADR-0006 keeps out of core (a non-calendar
fiscal year, or a report calendar that isn't quarterly at all, both need a
different mask, and this module has no opinion on which).
"""

from __future__ import annotations

from quant_core._typing import Panel, ZeroDenominatorPolicy
from quant_core._validate import require_aligned
from quant_core.factors.construction import value_ratio


def cumulative_to_quarterly(cumulative: Panel, *, is_period_start: Panel) -> Panel:
    """De-cumulate a within-fiscal-year cumulative series into discrete
    per-period values.

    China A-share financial statements report *cumulative* values within
    a fiscal year (Q1 standalone, Q2 = H1-to-date, Q3 = 9M-to-date, Q4 =
    full-year), so recovering each quarter's own contribution needs a
    diff *that resets at the start of each cycle* rather than a plain
    ``.diff()``.

    Parameters
    ----------
    cumulative : pd.Series | pd.DataFrame
    is_period_start : pd.Series | pd.DataFrame (bool)
        Same shape as ``cumulative``. True at every row that starts a new
        cumulative cycle (Q1 for standard calendar-year A-share reporting
        -- the caller decides what that means; see module docstring).

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``cumulative``. At a True row: the cumulative value
        itself (nothing to subtract off). Elsewhere: ``cumulative -
        cumulative.shift(1)``. First row is always NaN unless it is
        itself a period start.
    """
    require_aligned(cumulative, is_period_start, names=("cumulative", "is_period_start"))
    discrete = cumulative.diff()
    return discrete.where(~is_period_start, cumulative)


def trailing_twelve_months(quarterly: Panel) -> Panel:
    """Trailing-twelve-months: the sum of the four most recent discrete
    quarterly values (see :func:`cumulative_to_quarterly` -- feed this
    function *discrete* per-quarter values, not a still-cumulative
    series).

    Strict warm-up: the first three rows (and any row whose trailing
    window can't find four values) are NaN -- a partial-window sum is not
    a trailing-twelve-months figure at all, so unlike most rolling
    functions in this package this one does not take a ``min_periods``
    override.
    """
    return quarterly.rolling(window=4, min_periods=4).sum()


def year_over_year(
    values: Panel, *, periods_per_year: int, zero_denominator: ZeroDenominatorPolicy = "nan"
) -> Panel:
    """Growth versus the same period one year ago:
    ``(values - values.shift(periods_per_year)) /
    |values.shift(periods_per_year)|``.

    Parameters
    ----------
    values : pd.Series | pd.DataFrame
    periods_per_year : int
        How many rows make one year at ``values``'s own frequency (4 for
        quarterly, 12 for monthly, 1 for annual data). No default --
        the source this is ported from hardcoded 4 (quarterly) without
        saying so.
    zero_denominator : {"nan", "zero", "raise"}
        Delegates to :func:`quant_core.factors.construction.value_ratio`
        for the division, reusing its policy. One documented divergence
        from the source: this compares the shifted value to *exactly*
        zero, not to the source's ``abs(x) <= 1e-12`` near-zero threshold
        -- real financial data essentially never lands in that gap, and
        this module already has one zero-handling convention
        (:func:`value_ratio`'s), so it reuses it rather than introducing
        a second, threshold-based one.
    """
    shifted = values.shift(periods_per_year)
    return value_ratio(values - shifted, shifted.abs(), zero_denominator=zero_denominator)
