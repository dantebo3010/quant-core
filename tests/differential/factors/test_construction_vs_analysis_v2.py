"""Differential tests against analysis_v2/factors/quant_lab/{momentum,volatility}.py.

quant_lab is already wide-panel-native (unlike the rest of analysis_v2's
factors/, which is one FactorBase subclass per factor -- see
docs/migration/factor-core-plan.md section 2.1/2.2), so it differentials
cleanly against quant_core.factors.construction without any per-symbol
adapter.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.factors.construction import (
    amihud_illiquidity,
    momentum,
    realized_volatility,
    reversal,
)
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def quant_lab_momentum():
    return require_analysis_v2_dotted("analysis_v2.factors.quant_lab.momentum")


@pytest.fixture
def quant_lab_volatility():
    return require_analysis_v2_dotted("analysis_v2.factors.quant_lab.volatility")


def test_momentum_matches_quant_lab(quant_lab_momentum, panel_ohlc_factory):
    close = panel_ohlc_factory(60, 5, seed=11)["close"]
    ours = momentum(close, window=20, skip=0)
    theirs = quant_lab_momentum.momentum(close, 20)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=1e-10, equal_nan=True)


def test_reversal_matches_quant_lab(quant_lab_momentum, panel_ohlc_factory):
    close = panel_ohlc_factory(60, 5, seed=12)["close"]
    ours = reversal(close, window=15)
    theirs = quant_lab_momentum.reversal(close, 15)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=1e-10, equal_nan=True)


def test_realized_volatility_matches_quant_lab(quant_lab_volatility, panel_ohlc_factory):
    close = panel_ohlc_factory(60, 5, seed=13)["close"]
    returns = close.pct_change()
    ours = realized_volatility(returns, window=20, ddof=1, periods_per_year=None)
    theirs = quant_lab_volatility.volatility(close, 20)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=1e-10, equal_nan=True)


def test_amihud_illiquidity_matches_quant_lab(quant_lab_volatility, panel_ohlc_factory):
    panels = panel_ohlc_factory(60, 5, seed=14)
    close, volume = panels["close"], panels["volume"]
    returns = close.pct_change()
    ours = amihud_illiquidity(returns, volume, window=20)
    theirs = quant_lab_volatility.amihud_illiquidity(close, volume, 20)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=1e-8, equal_nan=True)
