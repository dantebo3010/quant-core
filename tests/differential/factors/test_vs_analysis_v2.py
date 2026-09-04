"""Differential tests against the four independent cross-sectional
implementations found in analysis_v2 (see docs/migration/inventory.md B1).

cross_rank and cross_zscore are checked against
analysis_v2.factors.cross_section_ops for exact agreement on the
uncontested behaviors (no ties, no zero-variance rows). The winsorize and
demean cases exercise the *documented disagreements* explicitly (see
module docstrings in quant_core.factors.cross_section) rather than
asserting exact equality with any single source, since the whole point of
those parameters is that the sources did not agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.cross_section import cross_rank, cross_zscore, winsorize
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def legacy_ops():
    return require_analysis_v2_module("analysis_v2/factors/cross_section_ops.py")


def test_cross_rank_matches_legacy(legacy_ops, panel_factory):
    panel = panel_factory(20, 15, seed=1)
    ours = cross_rank(panel)
    theirs = legacy_ops.cross_rank(panel)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True)


def test_cross_rank_clip_matches_legacy_safe_rank(legacy_ops, panel_factory):
    panel = panel_factory(20, 15, seed=2)
    ours = cross_rank(panel, clip=(0.01, 0.99))
    theirs = legacy_ops.safe_rank(panel)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True)


def test_cross_zscore_matches_legacy_on_nonzero_variance_rows(legacy_ops, panel_factory):
    # legacy cross_zscore returns NaN on zero-variance rows too (std.replace(0,nan)),
    # so this should agree with our default zero_variance="nan" everywhere.
    panel = panel_factory(20, 15, seed=3)
    ours = cross_zscore(panel, ddof=1, zero_variance="nan")
    theirs = legacy_ops.cross_zscore(panel)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), equal_nan=True, rtol=1e-10)


def test_winsorize_mad_matches_legacy_kernel_semantics(legacy_ops, rng):
    """The MAD method's clip boundaries should match the documented formula
    (median +/- n*MAD*1.4826) used by both cs_winsorize and
    winsorize_series in the source, even though we don't call their code
    directly (the kernel operates on long-format Series, not wide panels)."""
    values = rng.normal(size=50).tolist() + [1000.0]  # inject an outlier
    panel = pd.DataFrame({str(i): [v] for i, v in enumerate(values)})
    result = winsorize(panel, method="mad", mad_n=3.0)
    row = pd.Series(values)
    med = row.median()
    mad = (row - med).abs().median()
    scale = mad * 1.4826
    expected = row.clip(med - 3.0 * scale, med + 3.0 * scale)
    np.testing.assert_allclose(result.loc[0].to_numpy(), expected.to_numpy(), rtol=1e-8)
