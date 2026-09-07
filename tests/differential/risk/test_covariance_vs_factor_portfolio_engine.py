"""Differential tests against factor-portfolio-engine's two independent
``_nearest_psd`` copies -- the Batch 17 oracle source for
``quant_core.risk.covariance.project_psd``. See CHANGELOG.md Batch 17.

Requires FACTOR_PORTFOLIO_ENGINE_PATH to point at a checkout containing
``src/fpe``; skipped otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.risk.covariance import project_psd
from tests.differential._oracles import require_module_from_env


@pytest.fixture
def strategy_budget_model():
    return require_module_from_env(
        "FACTOR_PORTFOLIO_ENGINE_PATH", "src/fpe/packs/strategy_budget_v1/model.py"
    )


@pytest.fixture
def stock_target_solver():
    return require_module_from_env(
        "FACTOR_PORTFOLIO_ENGINE_PATH", "src/fpe/packs/stock_target_v1/solver.py"
    )


def _random_symmetric_indefinite(seed: int, k: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(k, k))
    return (a + a.T) / 2.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_project_psd_matches_strategy_budget_v1(strategy_budget_model, seed):
    a = _random_symmetric_indefinite(seed, k=6)
    got = project_psd(a)
    want = strategy_budget_model._nearest_psd(a)
    np.testing.assert_allclose(got, want, atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_project_psd_matches_stock_target_v1(stock_target_solver, seed):
    a = _random_symmetric_indefinite(seed, k=6)
    got = project_psd(a)
    want = stock_target_solver._nearest_psd(a)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_strategy_budget_and_stock_target_copies_are_the_same_algorithm(
    strategy_budget_model, stock_target_solver
):
    """The duplication this batch removes: both packs independently wrote
    the identical formula with no shared source between them."""
    a = _random_symmetric_indefinite(seed=7, k=5)
    np.testing.assert_allclose(
        strategy_budget_model._nearest_psd(a), stock_target_solver._nearest_psd(a), atol=1e-12
    )
