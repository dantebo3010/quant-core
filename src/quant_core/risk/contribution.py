"""Portfolio risk decomposition into per-asset marginal contributions.

Ports analysis_v2/backtesting/risk_decomp.py::decompose_risk. See
docs/migration/inventory.md section 3, B6.
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite, require_symmetric_psd


def risk_contribution(weights: np.ndarray, cov: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Decompose portfolio risk into marginal per-asset contributions.

    ``risk_contribution[i] = weights[i] * (cov @ weights)[i] / portfolio_vol``,
    ``pct[i] = risk_contribution[i] / portfolio_vol``. These sum (up to
    floating-point error) to ``portfolio_vol`` and ``1.0`` respectively,
    since risk contribution is an exact linear (Euler) decomposition of
    portfolio variance.

    Returns ``(0.0, zeros, zeros)`` if portfolio volatility is negligible
    (``< 1e-12``) -- contributions are undefined (0/0) at zero risk, not
    NaN. Matches risk_decomp.py::decompose_risk's formula exactly (the
    source additionally wraps this in per-asset dicts keyed by name and a
    ``RiskDecomposition`` dataclass; that bookkeeping is left to the
    caller here, consistent with this port's array-in/array-out
    convention).
    """
    weights = np.asarray(weights, dtype=float)
    require_finite(weights, name="risk_contribution: weights")
    cov = require_symmetric_psd(cov, name="risk_contribution: cov")
    if weights.ndim != 1 or weights.shape[0] != cov.shape[0]:
        raise ValueError(
            f"risk_contribution: weights shape {weights.shape} does not match covariance {cov.shape}"
        )
    port_var = float(weights @ cov @ weights)
    port_vol = np.sqrt(port_var)

    if port_vol < 1e-12:
        n = len(weights)
        return 0.0, np.zeros(n), np.zeros(n)

    mrc = cov @ weights / port_vol
    rc = weights * mrc
    rc_pct = rc / port_vol
    return float(port_vol), rc, rc_pct
