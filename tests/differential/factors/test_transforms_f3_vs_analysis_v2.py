"""Differential tests for the F3 additions to quant_core.factors.transforms
against analysis_v2/factors/expression/functions.py's "扩展时序算子"
section (decay_linear, ts_product, ts_av_diff) -- the ts_ops.py package
(quant_core.indicators) already differentials the rest of that section
(dma, ts_zscore, ts_argmax, ts_argmin, ts_corr, ts_cov) in
tests/differential/indicators/test_ts_ops_vs_analysis_v2.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.factors.transforms import decay_linear, ts_av_diff, ts_product
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def fn():
    return require_analysis_v2_dotted("analysis_v2.factors.expression.functions")


def test_decay_linear_matches_legacy(fn, series_factory):
    s = series_factory(30, seed=1)
    ours = decay_linear(s, window=6)
    theirs = fn.decay_linear(s, 6)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=1e-8)


def test_ts_product_matches_legacy(fn, series_factory):
    # small, near-1 values so the rolling product does not overflow/underflow
    s = series_factory(30, seed=2) * 0.01 + 1.0
    ours = ts_product(s, window=5)
    theirs = fn.ts_product(s, 5)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=1e-8)


def test_ts_av_diff_matches_legacy(fn, series_factory):
    s = series_factory(30, seed=3)
    ours = ts_av_diff(s, window=6)
    theirs = fn.ts_av_diff(s, 6)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True)
