"""Crossover signals: thin, trading-intent-named wrappers over
:func:`quant_core.indicators.ts_ops.cross`.

Per docs/architecture.md's dependency chain (``indicators -> factors ->
signals``), this module reuses the indicator layer's crossover primitive
rather than reimplementing it -- ``cross_above``/``cross_below`` are the
same boolean-crossing math, named for how a signal layer consumer reads
them (entry/exit direction) rather than how an indicator layer consumer
does (a comparison event).
"""

from __future__ import annotations

import pandas as pd

from quant_core.indicators.ts_ops import cross


def cross_above(left: pd.Series, right: pd.Series) -> pd.Series:
    """True where ``left`` crosses above ``right`` on this bar (was <= on
    the previous bar, is > now). See :func:`quant_core.indicators.ts_ops.cross`
    for the exact NaN handling (false, not NaN, wherever a prior value is
    undefined).
    """
    return cross(left, right)


def cross_below(left: pd.Series, right: pd.Series) -> pd.Series:
    """True where ``left`` crosses below ``right`` on this bar (was >= on
    the previous bar, is < now). Equivalent to ``cross_above(right, left)``.
    """
    return cross(right, left)
