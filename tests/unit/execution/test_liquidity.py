from __future__ import annotations

import numpy as np
import pytest

from quant_core.execution.liquidity import max_participation_weights


def test_max_participation_weights_hand_computed():
    adv = np.array([1_000_000.0, 2_000_000.0])
    result = max_participation_weights(adv, aum=10_000_000.0, max_participation=0.1)
    np.testing.assert_allclose(result, [0.01, 0.02])


def test_max_participation_weights_scales_linearly_with_max_participation():
    adv = np.array([1_000_000.0])
    half = max_participation_weights(adv, aum=1_000_000.0, max_participation=0.05)
    double = max_participation_weights(adv, aum=1_000_000.0, max_participation=0.1)
    np.testing.assert_allclose(double, half * 2.0)


def test_max_participation_weights_zero_adv_gives_zero_cap():
    adv = np.array([0.0, -5.0, 1_000_000.0])
    result = max_participation_weights(adv, aum=1_000_000.0, max_participation=0.1)
    np.testing.assert_allclose(result[:2], [0.0, 0.0])
    assert result[2] > 0.0


def test_max_participation_weights_rejects_non_positive_aum():
    with pytest.raises(ValueError):
        max_participation_weights(np.array([1.0]), aum=0.0, max_participation=0.1)


def test_max_participation_weights_rejects_non_positive_max_participation():
    with pytest.raises(ValueError):
        max_participation_weights(np.array([1.0]), aum=1.0, max_participation=0.0)
