"""Solver-based portfolio weight optimizers: minimum-variance, mean-variance,
and risk-budget (risk parity) allocation.

``weights.py`` covers B6's closed-form seeds (``equal_weight``,
``inverse_volatility_weights``) but its module docstring explicitly
deferred solver-based convergence to a later batch -- this module is that
batch. Ports the constrained-optimization half of
analysis_v2/backtesting/optimization.py (``mean_variance_optimization``,
``_mvo_solve``, ``risk_parity_optimization``). See
docs/migration/technical-spec.md section 2 and docs/domains/07-portfolio.md.

``minimum_variance_weights`` and ``mean_variance_weights`` are long-only
convex quadratic programs, solved with the optional ``solver`` extra
(cvxpy) -- without it they raise :class:`~quant_core.exceptions.NumericalError`
naming the missing extra rather than silently falling back to equal
weights (technical-spec section 2's explicit "not silently degrade" rule).
cvxpy is imported lazily inside each function body so importing
``quant_core`` itself never pulls it in (the CI dependency-leak probe).

``risk_budget_weights`` (equal risk contribution when ``budgets=None``) is
solved by cyclical coordinate descent on Spinu's convex reformulation
(Spinu 2013; Roncalli & Weisang 2012; Griveau-Billiotte 2013) -- a closed
per-coordinate update, no external solver dependency.

The source's ``risk_aversion: float = 1.0`` and (in `mean_variance_optimization`)
``use_shrinkage: bool = True`` silent defaults are not reproduced:
``risk_aversion`` is a risk-preference choice with no numerically-neutral
default (docs/versioning.md section 7), and shrinkage is a separate
decision left to the caller via :mod:`quant_core.risk.covariance` before
calling here -- this module takes a covariance matrix, not raw returns.

**Why there is no differential test against analysis_v2 here** (unlike
most B0-B16 ports): its SLSQP solver was found, while building this
batch's oracle comparison, to silently under-converge on realistic daily-
return-scale covariance matrices (variances ~1e-4) -- ``risk_parity_optimization``
returned ``converged=True`` after a single iteration with per-asset risk
contributions still ~20% apart (a risk-*parity* result that is not
parity), and ``mean_variance_optimization`` landed on a materially
suboptimal corner relative to this module's cvxpy solution on the same
inputs. Both report success; neither actually reached the optimum. Since
the whole point of an oracle is to be independently trustworthy, this
source is not one for these three functions -- correctness here instead
rests on closed-form analytic checks (diagonal-covariance minimum-variance
equals inverse-variance weighting; the unconstrained mean-variance
Lagrangian solution; equal-budget risk contributions verified against the
already-independently-tested :func:`quant_core.risk.contribution.risk_contribution`)
in ``tests/unit`` and ``tests/property``. See CHANGELOG.md's Batch 17
entry.
"""

from __future__ import annotations

import numpy as np

from quant_core._results import OptimizationResult
from quant_core.exceptions import InfeasibleError, NumericalError

_SOLVER_HINT = "install with: pip install 'quant-core[solver]'"


def _require_covariance(covariance: np.ndarray) -> np.ndarray:
    sigma = np.asarray(covariance, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(f"covariance must be a square 2D array, got shape {sigma.shape}")
    return sigma


def minimum_variance_weights(
    covariance: np.ndarray,
    *,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
) -> OptimizationResult:
    """Long-only (by default) minimum-variance weights.

    Solves ``minimize w'Sigma*w subject to sum(w) = 1, weight_bounds[0] <=
    w <= weight_bounds[1]`` as a convex QP via cvxpy (the ``solver``
    extra).

    Raises
    ------
    NumericalError
        If the ``solver`` extra is not installed.
    InfeasibleError
        If the solver does not reach an optimal (or optimal_inaccurate)
        status -- e.g. ``weight_bounds`` cannot sum to 1 over all assets.
    """
    sigma = _require_covariance(covariance)
    n = sigma.shape[0]
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NumericalError(
            f"minimum_variance_weights requires the 'solver' extra (cvxpy); {_SOLVER_HINT}"
        ) from exc

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(sigma))
    problem = cp.Problem(
        cp.Minimize(risk),
        [cp.sum(w) == 1, w >= weight_bounds[0], w <= weight_bounds[1]],
    )
    problem.solve()
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise InfeasibleError(f"minimum_variance_weights: solver status {problem.status!r}")

    weights = np.asarray(w.value, dtype=float)
    return OptimizationResult(
        weights=weights,
        objective_value=float(problem.value),
        converged=problem.status == "optimal",
        iterations=0,
    )


def mean_variance_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_aversion: float,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
) -> OptimizationResult:
    """Long-only (by default) mean-variance weights.

    Solves ``maximize w'mu - 0.5*risk_aversion*w'Sigma*w subject to
    sum(w) = 1, weight_bounds[0] <= w <= weight_bounds[1]`` as a convex QP
    via cvxpy (the ``solver`` extra).

    ``risk_aversion`` has no default: it is a risk-preference choice, not
    a numerically-neutral constant (docs/versioning.md section 7) -- the
    source's ``risk_aversion: float = 1.0`` silently picked one for every
    caller that didn't override it.

    Raises
    ------
    NumericalError
        If the ``solver`` extra is not installed.
    InfeasibleError
        If the solver does not reach an optimal (or optimal_inaccurate)
        status.
    """
    sigma = _require_covariance(covariance)
    mu = np.asarray(expected_returns, dtype=float)
    if mu.shape != (sigma.shape[0],):
        raise ValueError(
            f"expected_returns shape {mu.shape} does not match covariance {sigma.shape}"
        )
    n = sigma.shape[0]
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NumericalError(
            f"mean_variance_weights requires the 'solver' extra (cvxpy); {_SOLVER_HINT}"
        ) from exc

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(sigma))
    objective = cp.Maximize(w @ mu - 0.5 * risk_aversion * risk)
    problem = cp.Problem(
        objective,
        [cp.sum(w) == 1, w >= weight_bounds[0], w <= weight_bounds[1]],
    )
    problem.solve()
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise InfeasibleError(f"mean_variance_weights: solver status {problem.status!r}")

    weights = np.asarray(w.value, dtype=float)
    return OptimizationResult(
        weights=weights,
        objective_value=float(problem.value),
        converged=problem.status == "optimal",
        iterations=0,
    )


def risk_budget_weights(
    covariance: np.ndarray,
    *,
    budgets: np.ndarray | None = None,
    max_iterations: int = 100,
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Long-only risk-budget weights (risk parity when ``budgets=None``).

    Solves for weights whose fractional risk contributions match
    ``budgets`` (default: equal contribution, ``1/n`` each) via Spinu's
    convex reformulation -- ``minimize 0.5*y'Sigma*y - sum(budgets*log(y))``
    over ``y > 0``, then ``w = y / sum(y)`` -- solved by cyclical
    coordinate descent (Roncalli & Weisang 2012; Griveau-Billiotte 2013).
    Each coordinate update is the positive root of a univariate quadratic,
    so no external solver dependency is needed, unlike
    :func:`minimum_variance_weights` and :func:`mean_variance_weights`.

    Raises
    ------
    ValueError
        If ``budgets`` does not have shape ``(n,)``, sum to 1, or is not
        strictly positive; or if ``covariance`` has a non-positive
        diagonal entry (a degenerate/zero-variance asset breaks the
        per-coordinate update, which divides by that variance).
    NumericalError
        If coordinate descent has not converged to ``tolerance`` within
        ``max_iterations`` sweeps.
    """
    sigma = _require_covariance(covariance)
    n = sigma.shape[0]
    diag = np.diag(sigma)
    if np.any(diag <= 0):
        raise ValueError("risk_budget_weights: covariance diagonal must be strictly positive")

    if budgets is None:
        b = np.full(n, 1.0 / n)
    else:
        b = np.asarray(budgets, dtype=float)
        if b.shape != (n,):
            raise ValueError(f"budgets shape {b.shape} does not match covariance ({n},)")
        if not np.isclose(b.sum(), 1.0):
            raise ValueError(f"budgets must sum to 1.0, got {b.sum()}")
        if np.any(b <= 0):
            raise ValueError("budgets must be strictly positive")

    y = np.full(n, 1.0 / n)
    converged = False
    iterations = 0
    max_move = float("nan")
    for iterations in range(1, max_iterations + 1):
        y_prev = y.copy()
        for i in range(n):
            off_diag_term = sigma[i] @ y - diag[i] * y[i]
            discriminant = off_diag_term**2 + 4.0 * diag[i] * b[i]
            y[i] = (-off_diag_term + np.sqrt(discriminant)) / (2.0 * diag[i])
        max_move = float(np.max(np.abs(y - y_prev)))
        if max_move < tolerance:
            converged = True
            break

    if not converged:
        raise NumericalError(
            f"risk_budget_weights: did not converge within {max_iterations} iterations "
            f"(largest coordinate move {max_move:.3e} >= tolerance {tolerance:.3e})"
        )

    weights = y / y.sum()
    objective_value = float(weights @ sigma @ weights)
    return OptimizationResult(
        weights=weights,
        objective_value=objective_value,
        converged=converged,
        iterations=iterations,
    )
