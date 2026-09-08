"""Shared immutable result value objects.

Only added when a function needs to return more than one number with clear
field-level meaning. Do not use bare tuples for multi-value returns
(see docs/api-design.md section 2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DrawdownResult:
    """Drawdown series plus summary scalars.

    Attributes
    ----------
    series : pd.Series
        Drawdown at each point, in [-1, 0] as a fraction of the running peak.
    max_drawdown : float
        Most negative value in ``series``.
    trough_index : object
        Index label at which the max drawdown occurred.
    recovery_periods : int | None
        Number of periods from trough back to the prior peak, or None if the
        series has not recovered by its last observation.
    """

    series: object
    max_drawdown: float
    trough_index: object
    recovery_periods: int | None


@dataclass(frozen=True)
class ICSummary:
    """Summary statistics for a cross-sectional IC time series."""

    ic_series: object
    mean: float
    std: float
    ir: float
    positive_ratio: float
    n_periods: int


@dataclass(frozen=True)
class SplitFold:
    """One train/test fold from a time-ordered split.

    Attributes
    ----------
    train_start, train_end : int
        Half-open ``[train_start, train_end)`` integer position range for
        the training set (suitable for ``.iloc[train_start:train_end]``).
    test_start, test_end : int
        Half-open ``[test_start, test_end)`` integer position range for
        the test set. ``test_start`` already reflects any purge gap;
        ``train_end`` already reflects any embargo shrinkage -- both
        splitters guarantee ``train_end <= test_start``.
    """

    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass(frozen=True)
class RegressionResult:
    """Result of a single cross-sectional or time-series OLS fit."""

    residuals: object
    params: object
    r_squared: float
    n_obs: int


@dataclass(frozen=True)
class OptimizationResult:
    """Solved portfolio weights plus solver diagnostics.

    Attributes
    ----------
    weights : np.ndarray
        Solved weights, summing to 1 up to solver tolerance.
    objective_value : float
        The optimizer's objective at ``weights`` (portfolio variance for
        minimum-variance and risk-budget weights; the mean-variance
        utility ``w'mu - 0.5*risk_aversion*w'Sigma*w`` for mean-variance
        weights).
    converged : bool
        Whether the solver reported a clean optimum, as opposed to an
        inaccurate/degraded one.
    iterations : int
        Solver iteration count for iterative methods (risk-budget's
        cyclical coordinate descent); 0 for cvxpy-backed solvers, which do
        not expose a uniform iteration count across backends -- use
        ``converged`` instead.
    """

    weights: object
    objective_value: float
    converged: bool
    iterations: int


@dataclass(frozen=True)
class FillResult:
    """A single reference fill: quantity filled and its notional value.

    Attributes
    ----------
    filled_quantity : float
        Signed quantity actually filled (positive = buy, negative =
        sell) -- may be smaller in magnitude than requested if liquidity
        was limited.
    notional : float
        ``filled_quantity * price`` -- signed, same convention.
    """

    filled_quantity: float
    notional: float
