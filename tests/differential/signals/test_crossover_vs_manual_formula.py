"""Differential test for signals.crossover against an independent
hand-derived reference. cross_above/cross_below are thin renamed wrappers
over indicators.ts_ops.cross (see the module docstring) -- a single
unambiguous boolean-crossing condition, unlike the rest of quant_core
.signals (threshold/ranking/holding/combination), which stayed Tier 2
conventions with no applicable public-library formula. See
docs/numerical-comparison.md for why this one function in an otherwise
Tier-2 module gets a 'manual' oracle while its neighbors do not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.signals.crossover import cross_above, cross_below


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cross_above_below_match_manual_formula(seed):
    rng = np.random.default_rng(seed)
    n = 60
    x = pd.Series(rng.normal(size=n))
    y = pd.Series(rng.normal(size=n))

    above = cross_above(x, y)
    x_prev, y_prev = x.shift(1), y.shift(1)
    ref_above = ((x > y) & (x_prev <= y_prev)).where(x_prev.notna() & y_prev.notna(), other=False)
    pd.testing.assert_series_equal(above, ref_above, check_names=False)

    below = cross_below(x, y)
    ref_below = ((x < y) & (x_prev >= y_prev)).where(x_prev.notna() & y_prev.notna(), other=False)
    pd.testing.assert_series_equal(below, ref_below, check_names=False)
