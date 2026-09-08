from __future__ import annotations

import numpy as np
import pytest

from quant_core.market_rules.sizing import meets_minimum, round_to_lot


def test_round_to_lot_is_execution_round_lots():
    from quant_core.execution.sizing import round_lots

    quantities = np.array([250.0, 34.0])
    lots = np.array([100.0, 10.0])
    np.testing.assert_array_equal(round_to_lot(quantities, lots), round_lots(quantities, lots))


def test_meets_minimum_hand_computed():
    result = meets_minimum(np.array([1.0, 100.0]), np.array([5.0, 5.0]), minimum_value=10.0)
    assert list(result) == [False, True]


def test_meets_minimum_boundary_is_inclusive():
    result = meets_minimum(np.array([2.0]), np.array([5.0]), minimum_value=10.0)
    assert list(result) == [True]


def test_meets_minimum_uses_absolute_quantity():
    result = meets_minimum(np.array([-100.0]), np.array([5.0]), minimum_value=10.0)
    assert list(result) == [True]


def test_meets_minimum_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        meets_minimum(np.array([1.0, 2.0]), np.array([1.0]), minimum_value=1.0)
