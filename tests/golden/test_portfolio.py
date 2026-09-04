"""Golden anchors for quant_core.portfolio.weights."""

from __future__ import annotations

import numpy as np

from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_equal_weight():
    result = equal_weight(7)
    assert_golden("portfolio.equal_weight", {"n": 7}, list(result), rtol=RTOL, atol=ATOL)


def test_golden_inverse_volatility_weights():
    vols = np.array([0.1, 0.2, 0.15, 0.3, 0.05])
    result = inverse_volatility_weights(vols)
    assert_golden("portfolio.inverse_volatility_weights", {"vols": [0.1, 0.2, 0.15, 0.3, 0.05]}, list(result), rtol=RTOL, atol=ATOL)
