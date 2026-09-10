"""Portfolio-level risk exposure, tracking error, and scenario/stress math.

Covers the remaining Tier 1 (deterministic) candidates from
docs/domains/06-risk.md's "组合风险与暴露" and "压力和情景" sections that
weren't yet implemented: historical VaR/CVaR, factor exposure aggregation,
ex-ante (risk-model) tracking error, and linear stress/scenario projection.
`portfolio_volatility`/`marginal_risk_contribution`/`component_risk_contribution`
from the same doc section are already covered by
:func:`quant_core.risk.contribution.risk_contribution` under different
names -- not duplicated here.

All are Tier 1 under ADR-0006 (deterministic math with a textbook/analytic
expected result), so none needed a second real consumer to admit.
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_no_inf, require_positive


def historical_var(returns: np.ndarray, *, level: float = 0.95) -> float:
    """Historical (empirical) Value at Risk, as a positive loss magnitude.

    ``level`` is the confidence level (e.g. ``0.95``): returns are expected
    to fall below ``-VaR`` with probability ``1 - level``. Computed as the
    negated ``(1 - level)`` empirical percentile of ``returns`` -- no
    distributional assumption. A negative result is possible (and not
    clipped to zero) when even the worst ``(1 - level)`` tail is a gain,
    meaning there is no loss at that confidence level; clipping would hide
    that information.

    ``level`` defaults to the near-universal 95% convention (unlike most
    business-semantic constants in this package -- see docs/versioning.md
    section 7) because it is a statistical-convention default akin to
    alpha=0.05 in hypothesis testing, not a figure that regulation or
    business convention redefines.
    """
    values = np.asarray(returns, dtype=float)
    require_no_inf(values, name="historical_var: returns")
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan")
    require_positive(level, name="historical_var: level")
    if level >= 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    quantile = np.percentile(values, (1.0 - level) * 100.0)
    return float(-quantile)


def historical_cvar(returns: np.ndarray, *, level: float = 0.95) -> float:
    """Historical (empirical) Conditional VaR / Expected Shortfall, as a
    positive loss magnitude: the mean of all returns at or below the
    ``historical_var`` threshold.

    See :func:`historical_var` for the ``level`` convention and why it has
    a default here.
    """
    values = np.asarray(returns, dtype=float)
    require_no_inf(values, name="historical_cvar: returns")
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan")
    require_positive(level, name="historical_cvar: level")
    if level >= 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    threshold = np.percentile(values, (1.0 - level) * 100.0)
    tail = values[values <= threshold]
    if tail.size == 0:
        tail = np.array([threshold])
    return float(-tail.mean())


def factor_exposure(weights: np.ndarray, exposures: np.ndarray) -> np.ndarray:
    """Portfolio-level factor exposure: ``weights @ exposures``.

    ``exposures`` is an ``(n_assets, n_factors)`` matrix of each asset's
    loading on each factor; ``weights`` is ``(n_assets,)``. Returns
    ``(n_factors,)`` -- the weighted-average exposure to each factor.
    """
    w = np.asarray(weights, dtype=float)
    e = np.asarray(exposures, dtype=float)
    require_no_inf(w, name="factor_exposure: weights")
    require_no_inf(e, name="factor_exposure: exposures")
    if e.ndim != 2 or e.shape[0] != w.shape[0]:
        raise ValueError(
            f"exposures must have shape (len(weights), n_factors); got weights "
            f"{w.shape} and exposures {e.shape}"
        )
    return w @ e


def tracking_error(
    weights: np.ndarray, benchmark_weights: np.ndarray, covariance: np.ndarray
) -> float:
    """Ex-ante (risk-model) tracking error: the annualization-free standard
    deviation of active-weight risk, ``sqrt((w-b)' Sigma (w-b))``.

    This is the *forward-looking* tracking error implied by a covariance
    matrix, computed from static weights -- distinct from
    :func:`quant_core.evaluation.benchmark.information_ratio`'s tracking
    error, which is the *realized* (ex-post) standard deviation of an
    actual excess-return time series. Same name, different inputs and
    different question (risk model vs. realized history); both are kept
    because both are standard usages of the term.
    """
    active = np.asarray(weights, dtype=float) - np.asarray(benchmark_weights, dtype=float)
    sigma = np.asarray(covariance, dtype=float)
    variance = float(active @ sigma @ active)
    return float(np.sqrt(max(variance, 0.0)))


def stress_pnl(positions: np.ndarray, shocks: np.ndarray) -> float | np.ndarray:
    """Linear stress P&L: ``shocks @ positions``.

    ``positions`` is ``(n_assets,)`` (currency or share exposure per
    asset, sign-aware for short positions). ``shocks`` is either
    ``(n_assets,)`` for a single scenario (a per-asset price/return
    shock), returning a scalar float, or ``(n_scenarios, n_assets)`` for
    several scenarios at once, returning an ``(n_scenarios,)`` array.
    """
    p = np.asarray(positions, dtype=float)
    s = np.asarray(shocks, dtype=float)
    require_no_inf(p, name="stress_pnl: positions")
    require_no_inf(s, name="stress_pnl: shocks")
    if s.ndim == 1:
        if s.shape != p.shape:
            raise ValueError(f"shocks shape {s.shape} does not match positions {p.shape}")
        return float(s @ p)
    if s.ndim == 2:
        if s.shape[1] != p.shape[0]:
            raise ValueError(
                f"shocks shape {s.shape} does not match positions ({p.shape[0]},) on axis 1"
            )
        return s @ p
    raise ValueError(f"shocks must be 1D or 2D, got shape {s.shape}")


def scenario_returns(exposures: np.ndarray, factor_shocks: np.ndarray) -> np.ndarray:
    """Project factor shocks to per-asset returns through a factor-exposure
    matrix: ``factor_shocks @ exposures.T``.

    ``exposures`` is ``(n_assets, n_factors)``. ``factor_shocks`` is either
    ``(n_factors,)`` for a single scenario, returning ``(n_assets,)``, or
    ``(n_scenarios, n_factors)`` for several scenarios, returning
    ``(n_scenarios, n_assets)``. Feed the result to :func:`stress_pnl`
    (with matching ``positions``) to get scenario P&L.
    """
    e = np.asarray(exposures, dtype=float)
    f = np.asarray(factor_shocks, dtype=float)
    require_no_inf(e, name="scenario_returns: exposures")
    require_no_inf(f, name="scenario_returns: factor_shocks")
    if e.ndim != 2:
        raise ValueError(f"exposures must be 2D (n_assets, n_factors), got shape {e.shape}")
    if f.ndim == 1:
        if f.shape[0] != e.shape[1]:
            raise ValueError(
                f"factor_shocks shape {f.shape} does not match exposures {e.shape} on axis 1"
            )
        return e @ f
    if f.ndim == 2:
        if f.shape[1] != e.shape[1]:
            raise ValueError(
                f"factor_shocks shape {f.shape} does not match exposures {e.shape} on axis 1"
            )
        return f @ e.T
    raise ValueError(f"factor_shocks must be 1D or 2D, got shape {f.shape}")
