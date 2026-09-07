"""Golden anchor for explicit forward-return labels."""

from __future__ import annotations

from quant_core.evaluation import forward_returns
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_forward_returns(series_factory):
    prices = series_factory(40, seed=1301)
    result = forward_returns(prices, periods=5, entry_shift=1)
    assert_golden(
        "evaluation.forward_returns",
        {"seed": 1301, "periods": 5, "entry_shift": 1},
        result,
        rtol=RTOL,
        atol=ATOL,
    )
