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
class RegressionResult:
    """Result of a single cross-sectional or time-series OLS fit."""

    residuals: object
    params: object
    r_squared: float
    n_obs: int
