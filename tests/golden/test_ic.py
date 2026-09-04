"""Golden anchors for quant_core.evaluation.ic."""

from __future__ import annotations

from quant_core.evaluation.ic import cross_sectional_ic, ic_decay, ic_ir, ic_mean, ic_std
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_cross_sectional_ic(panel_factory):
    factor = panel_factory(30, 15, seed=401, holes=True)
    returns = panel_factory(30, 15, seed=402, holes=True)
    result = cross_sectional_ic(factor, returns, min_observations=5)
    assert_golden("evaluation.cross_sectional_ic", {"seed": [401, 402]}, result, rtol=RTOL, atol=ATOL)


def test_golden_ic_summary_stats(panel_factory):
    factor = panel_factory(30, 15, seed=403, holes=True)
    returns = panel_factory(30, 15, seed=404, holes=True)
    ic_series = cross_sectional_ic(factor, returns, min_observations=5)
    assert_golden("evaluation.ic_mean", {"seed": [403, 404]}, ic_mean(ic_series), rtol=RTOL, atol=ATOL)
    assert_golden("evaluation.ic_std", {"seed": [403, 404]}, ic_std(ic_series), rtol=RTOL, atol=ATOL)
    assert_golden("evaluation.ic_ir", {"seed": [403, 404]}, ic_ir(ic_series), rtol=RTOL, atol=ATOL)
    assert_golden("evaluation.ic_decay", {"seed": [403, 404]}, ic_decay(ic_series), rtol=RTOL, atol=ATOL)
