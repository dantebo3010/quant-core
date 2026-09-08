from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.diagnostics import validate_weights


def test_validate_weights_feasible_case():
    result = validate_weights(np.array([0.4, 0.6]))
    assert result.budget_residual == pytest.approx(0.0)
    assert result.bounds_violation == pytest.approx(0.0)
    assert result.group_violations == {}
    assert result.turnover is None
    assert result.turnover_violation is None
    assert result.is_feasible


def test_validate_weights_budget_residual():
    result = validate_weights(np.array([0.5, 0.4]))  # sums to 0.9
    assert result.budget_residual == pytest.approx(0.1)
    assert not result.is_feasible


def test_validate_weights_custom_budget():
    result = validate_weights(np.array([1.0, 1.0]), budget=2.0)
    assert result.budget_residual == pytest.approx(0.0)


def test_validate_weights_bounds_violation():
    result = validate_weights(np.array([-0.1, 1.1]), weight_bounds=(0.0, 1.0))
    assert result.bounds_violation == pytest.approx(0.1)
    assert not result.is_feasible


def test_validate_weights_group_violation():
    result = validate_weights(
        np.array([0.5, 0.3, 0.2]),
        group_membership=np.array(["a", "a", "b"]),
        group_bounds={"a": (0.0, 0.6), "b": (0.3, 1.0)},
    )
    # group a = 0.8 (violates upper 0.6 by 0.2); group b = 0.2 (violates lower 0.3 by 0.1)
    assert result.group_violations["a"] == pytest.approx(0.2)
    assert result.group_violations["b"] == pytest.approx(0.1)
    assert not result.is_feasible


def test_validate_weights_group_within_bounds():
    result = validate_weights(
        np.array([0.5, 0.5]),
        group_membership=np.array(["a", "b"]),
        group_bounds={"a": (0.0, 1.0), "b": (0.0, 1.0)},
    )
    assert result.group_violations == {"a": 0.0, "b": 0.0}
    assert result.is_feasible


def test_validate_weights_group_membership_and_bounds_must_pair():
    with pytest.raises(ValueError):
        validate_weights(np.array([0.5, 0.5]), group_membership=np.array(["a", "b"]))
    with pytest.raises(ValueError):
        validate_weights(np.array([0.5, 0.5]), group_bounds={"a": (0.0, 1.0)})


def test_validate_weights_group_bounds_unknown_group_raises():
    with pytest.raises(ValueError):
        validate_weights(
            np.array([0.5, 0.5]),
            group_membership=np.array(["a", "a"]),
            group_bounds={"b": (0.0, 1.0)},
        )


def test_validate_weights_turnover_hand_computed():
    result = validate_weights(
        np.array([0.6, 0.4]), previous_weights=np.array([0.5, 0.5]), turnover_limit=0.2
    )
    assert result.turnover == pytest.approx(0.1)
    assert result.turnover_violation == pytest.approx(0.0)
    assert result.is_feasible


def test_validate_weights_turnover_violation():
    result = validate_weights(
        np.array([0.9, 0.1]), previous_weights=np.array([0.5, 0.5]), turnover_limit=0.1
    )
    assert result.turnover == pytest.approx(0.4)
    assert result.turnover_violation == pytest.approx(0.3)
    assert not result.is_feasible


def test_validate_weights_previous_weights_and_turnover_limit_must_pair():
    with pytest.raises(ValueError):
        validate_weights(np.array([0.5, 0.5]), previous_weights=np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        validate_weights(np.array([0.5, 0.5]), turnover_limit=0.1)


def test_validate_weights_combined_violations_all_reported():
    result = validate_weights(
        np.array([1.2, -0.3]),
        weight_bounds=(0.0, 1.0),
        previous_weights=np.array([0.0, 1.0]),
        turnover_limit=0.05,
    )
    assert result.budget_residual == pytest.approx(0.1)
    assert result.bounds_violation == pytest.approx(0.3)
    assert result.turnover_violation is not None and result.turnover_violation > 0
    assert not result.is_feasible
