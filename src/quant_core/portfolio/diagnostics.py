"""Post-hoc weight validation: check any weights vector (from any of this
package's optimizers, or from an external source) against budget, bounds,
group-exposure and turnover constraints, reporting residuals rather than
just pass/fail.

See docs/domains/07-portfolio.md's "约束与诊断" section, which calls for
"求解状态、目标值和约束残差" (solve status, objective value, and
constraint residuals) rather than a bare weights array. The optimizers in
:mod:`quant_core.portfolio.optimization` already report solve status and
objective value in their own ``OptimizationResult``; this function is the
residual-diagnostics half, and is useful standalone since it does not
require the weights to have come from one of this package's solvers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_core._validate import require_finite


@dataclass(frozen=True)
class WeightValidationResult:
    """Constraint residuals for a weights vector.

    Every residual is signed so that ``0`` means "exactly on the
    constraint" and a positive value means "violated by this much" --
    values are never negative (a slack constraint reports ``0.0``, not a
    negative residual).

    Attributes
    ----------
    budget_residual : float
        ``abs(sum(weights) - budget)``.
    bounds_violation : float
        Largest amount by which any single weight falls outside
        ``weight_bounds``, or ``0.0`` if none do.
    group_violations : dict
        Per group id (only groups present in ``group_bounds``), the
        amount by which that group's total weight falls outside its
        ``(lower, upper)`` bound; ``0.0`` for a group within bounds.
    turnover : float | None
        One-way turnover against ``previous_weights``
        (``sum(|weights - previous_weights|) / 2``), matching
        :func:`quant_core.evaluation.performance.turnover`'s convention.
        ``None`` if ``previous_weights`` was not given.
    turnover_violation : float | None
        ``max(0, turnover - turnover_limit)``, or ``None`` if
        ``turnover_limit`` was not given.
    is_feasible : bool
        Whether every residual above is within ``tolerance`` of zero.
    """

    budget_residual: float
    bounds_violation: float
    group_violations: dict[object, float]
    turnover: float | None
    turnover_violation: float | None
    is_feasible: bool


def validate_weights(
    weights: np.ndarray,
    *,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    budget: float = 1.0,
    group_membership: np.ndarray | None = None,
    group_bounds: dict[object, tuple[float, float]] | None = None,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
    tolerance: float = 1e-6,
) -> WeightValidationResult:
    """Check ``weights`` against budget, bounds, group-exposure and
    turnover constraints, returning residuals rather than raising.

    ``group_membership``/``group_bounds`` and ``previous_weights``/
    ``turnover_limit`` are each optional but must be given together (like
    the same-named parameter pairs on
    :mod:`quant_core.portfolio.optimization`'s solvers).
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1:
        raise ValueError(f"validate_weights: weights must be 1D, got shape {w.shape}")
    require_finite(w, name="validate_weights: weights")
    require_finite(budget, name="validate_weights: budget")
    require_finite(weight_bounds, name="validate_weights: weight_bounds")
    if weight_bounds[0] > weight_bounds[1]:
        raise ValueError("validate_weights: weight_bounds lower must not exceed upper")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            f"validate_weights: tolerance must be finite and non-negative, got {tolerance!r}"
        )
    n = w.shape[0]

    budget_residual = float(abs(w.sum() - budget))

    lower_violation = np.clip(weight_bounds[0] - w, 0.0, None)
    upper_violation = np.clip(w - weight_bounds[1], 0.0, None)
    bounds_violation = float(np.max(lower_violation + upper_violation)) if n > 0 else 0.0

    if (group_membership is None) != (group_bounds is None):
        raise ValueError("group_membership and group_bounds must be given together")
    group_violations: dict[object, float] = {}
    if group_membership is not None and group_bounds is not None:
        membership = np.asarray(group_membership)
        if membership.shape != (n,):
            raise ValueError(f"group_membership shape {membership.shape} does not match ({n},)")
        for group_id, (lo, hi) in group_bounds.items():
            mask = membership == group_id
            if not mask.any():
                raise ValueError(
                    f"group_bounds has group {group_id!r} not present in group_membership"
                )
            group_total = float(w[mask].sum())
            violation = max(0.0, lo - group_total, group_total - hi)
            group_violations[group_id] = violation

    if (previous_weights is None) != (turnover_limit is None):
        raise ValueError("previous_weights and turnover_limit must be given together")
    turnover: float | None = None
    turnover_violation: float | None = None
    if previous_weights is not None and turnover_limit is not None:
        prev = np.asarray(previous_weights, dtype=float)
        if prev.shape != (n,):
            raise ValueError(f"previous_weights shape {prev.shape} does not match ({n},)")
        require_finite(prev, name="validate_weights: previous_weights")
        require_finite(turnover_limit, name="validate_weights: turnover_limit")
        if turnover_limit < 0:
            raise ValueError("validate_weights: turnover_limit must be non-negative")
        turnover = float(np.sum(np.abs(w - prev)) / 2.0)
        turnover_violation = max(0.0, turnover - turnover_limit)

    is_feasible = (
        budget_residual <= tolerance
        and bounds_violation <= tolerance
        and all(v <= tolerance for v in group_violations.values())
        and (turnover_violation is None or turnover_violation <= tolerance)
    )

    return WeightValidationResult(
        budget_residual=budget_residual,
        bounds_violation=bounds_violation,
        group_violations=group_violations,
        turnover=turnover,
        turnover_violation=turnover_violation,
        is_feasible=is_feasible,
    )
