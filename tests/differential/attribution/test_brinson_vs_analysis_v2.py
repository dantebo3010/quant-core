"""Differential test against analysis_v2/backtesting/attribution.py::
brinson_attribution -- the oracle for quant_core.attribution.brinson.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.attribution.brinson import brinson_attribution
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def attribution_module():
    return require_analysis_v2_module("analysis_v2/backtesting/attribution.py")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_brinson_attribution_matches_analysis_v2(attribution_module, seed):
    rng = np.random.default_rng(seed)
    n_periods, n_groups = 25, 5
    dates = pd.bdate_range("2024-01-02", periods=n_periods)
    groups = [f"sector_{i}" for i in range(n_groups)]

    pw = rng.dirichlet(np.ones(n_groups), size=n_periods)
    bw = rng.dirichlet(np.ones(n_groups), size=n_periods)
    pr = rng.normal(0.0, 0.02, size=(n_periods, n_groups))
    br = rng.normal(0.0, 0.02, size=(n_periods, n_groups))

    result = brinson_attribution(pw, bw, pr, br)

    oracle = attribution_module.brinson_attribution(
        pd.DataFrame(pw, index=dates, columns=groups),
        pd.DataFrame(bw, index=dates, columns=groups),
        pd.DataFrame(pr, index=dates, columns=groups),
        pd.DataFrame(br, index=dates, columns=groups),
    )

    assert result.total_return == pytest.approx(oracle.total_return, abs=1e-10)
    assert result.allocation_return == pytest.approx(oracle.allocation_return, abs=1e-10)
    assert result.selection_return == pytest.approx(oracle.selection_return, abs=1e-10)
    assert result.interaction_return == pytest.approx(oracle.interaction_return, abs=1e-10)

    oracle_allocation_by_group = (
        oracle.allocation_details["allocation_effect"].reindex(groups).to_numpy()
    )
    oracle_selection_by_group = (
        oracle.selection_details["selection_effect"].reindex(groups).to_numpy()
    )
    oracle_interaction_by_group = (
        oracle.interaction_details["interaction_effect"].reindex(groups).to_numpy()
    )
    np.testing.assert_allclose(result.allocation_by_group, oracle_allocation_by_group, atol=1e-10)
    np.testing.assert_allclose(result.selection_by_group, oracle_selection_by_group, atol=1e-10)
    np.testing.assert_allclose(result.interaction_by_group, oracle_interaction_by_group, atol=1e-10)
