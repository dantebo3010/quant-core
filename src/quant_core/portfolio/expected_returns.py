"""Expected-return estimators: inputs to the mean-variance-family
optimizers in :mod:`quant_core.portfolio.optimization`, not part of those
optimizers themselves.

PyPortfolioOpt's own documentation warns that a bad expected-returns
estimate can be worse than not using one at all -- these are simple,
well-known estimators (historical mean, EWMA mean, Black-Litterman
posterior), not a claim that any one of them is *the* right choice for a
given strategy.
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite, require_positive, require_symmetric_psd


def historical_mean_return(returns: np.ndarray, *, periods_per_year: float) -> np.ndarray:
    """Annualized historical mean return per asset: ``mean(returns, axis=0)
    * periods_per_year``.

    ``returns`` is ``(n_periods, n_assets)``. ``periods_per_year`` has no
    default (docs/versioning.md section 7: the source repos hardcoded 252
    in nine call sites, and A-share/weekly/monthly conventions differ).
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"historical_mean_return: returns must be 2D, got shape {r.shape}")
    require_finite(r, name="historical_mean_return: returns")
    require_positive(periods_per_year, name="historical_mean_return: periods_per_year")
    return np.mean(r, axis=0) * periods_per_year


def ewma_expected_return(
    returns: np.ndarray, *, halflife: float, periods_per_year: float
) -> np.ndarray:
    """Annualized EWMA (exponentially-weighted) mean return per asset --
    more responsive to recent observations than
    :func:`historical_mean_return`, using the same half-life-driven decay
    weighting as :func:`quant_core.risk.covariance.ewma_covariance`.

    ``returns`` is ``(n_periods, n_assets)``, oldest observation first
    (row 0). Both ``halflife`` and ``periods_per_year`` have no default.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or r.shape[0] == 0:
        raise ValueError(
            f"ewma_expected_return: returns must be a non-empty 2D array, got shape {r.shape}"
        )
    require_finite(r, name="ewma_expected_return: returns")
    require_positive(halflife, name="ewma_expected_return: halflife")
    require_positive(periods_per_year, name="ewma_expected_return: periods_per_year")
    n = r.shape[0]
    lam = 0.5 ** (1.0 / halflife)
    age = np.arange(n)[::-1]
    weights = lam**age
    weights = weights / weights.sum()
    return (weights @ r) * periods_per_year


def black_litterman_posterior(
    market_weights: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_aversion: float,
    views_matrix: np.ndarray,
    views_returns: np.ndarray,
    views_uncertainty: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Black-Litterman posterior expected returns, blending market
    equilibrium with investor views (Black & Litterman 1992).

    Implied equilibrium returns: ``pi = risk_aversion * Sigma @ market_weights``.
    Posterior: ``mu_bl = [(tau*Sigma)^-1 + P'*Omega^-1*P]^-1 @
    [(tau*Sigma)^-1 @ pi + P'*Omega^-1 @ Q]``, the standard closed form.

    Parameters
    ----------
    views_matrix : np.ndarray
        ``P``, ``(k_views, n_assets)``: each row picks out which assets a
        view is about.
    views_returns : np.ndarray
        ``Q``, ``(k_views,)``: the view's expected-return values.
    views_uncertainty : np.ndarray
        ``Omega``'s diagonal, ``(k_views,)``: variance (not std) of each
        view's own uncertainty. No default -- confidence in a view is
        the caller's judgment call, this function does not invent one
        (unlike some implementations' "proportional to prior variance"
        default).
    tau : float
        Scalar reflecting uncertainty in the equilibrium estimate itself
        (commonly small, e.g. 0.01-0.05 in the literature, but no
        universal value -- no default here).

    Raises
    ------
    ValueError
        If ``views_matrix``/``views_returns``/``views_uncertainty`` shapes
        are inconsistent.
    """
    sigma = require_symmetric_psd(covariance, name="black_litterman_posterior: covariance")
    w_mkt = np.asarray(market_weights, dtype=float)
    p = np.asarray(views_matrix, dtype=float)
    q = np.asarray(views_returns, dtype=float)
    omega_diag = np.asarray(views_uncertainty, dtype=float)

    n = sigma.shape[0]
    if w_mkt.shape != (n,):
        raise ValueError(f"market_weights shape {w_mkt.shape} does not match ({n},)")
    require_finite(w_mkt, name="black_litterman_posterior: market_weights")
    require_positive(risk_aversion, name="black_litterman_posterior: risk_aversion")
    require_positive(tau, name="black_litterman_posterior: tau")
    k = p.shape[0] if p.ndim == 2 else 0
    if p.shape != (k, n):
        raise ValueError(f"views_matrix shape {p.shape} does not match (k_views, {n})")
    if q.shape != (k,):
        raise ValueError(f"views_returns shape {q.shape} does not match (k_views,) = ({k},)")
    if omega_diag.shape != (k,):
        raise ValueError(
            f"views_uncertainty shape {omega_diag.shape} does not match (k_views,) = ({k},)"
        )
    require_finite(p, name="black_litterman_posterior: views_matrix")
    require_finite(q, name="black_litterman_posterior: views_returns")
    require_positive(omega_diag, name="black_litterman_posterior: views_uncertainty")

    pi = risk_aversion * sigma @ w_mkt
    if k == 0:
        return pi

    tau_sigma = tau * sigma
    inv_tau_sigma = np.linalg.inv(tau_sigma)
    omega_inv = np.diag(1.0 / omega_diag)
    p_omega_p = p.T @ omega_inv @ p
    posterior_cov = np.linalg.inv(inv_tau_sigma + p_omega_p)
    mu_bl = posterior_cov @ (inv_tau_sigma @ pi + p.T @ omega_inv @ q)
    return mu_bl
