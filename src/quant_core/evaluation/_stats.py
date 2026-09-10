"""Normal and Student-t distribution functions, implemented without scipy.

quant_core keeps scipy out of its runtime dependency set
(docs/migration/technical-spec.md section 2). Several significance tests
in the source (ic_significance, ic_newey_west_tstat, block_bootstrap_ic_test,
compute_dsr) call scipy.stats.norm.cdf/ppf and scipy.stats.t.cdf; this
module reimplements exactly those four functions in pure numpy, verified
by differential test against scipy to a tight tolerance
(tests/differential/evaluation/test_stats_vs_scipy.py).

Algorithms:
  - normal_cdf: closed form via math.erf (exact to float precision).
  - normal_ppf: Acklam's rational approximation (Wichura AS241-class
    accuracy, ~1.15e-9 relative error), refined by one step of
    Halley's method for full double precision.
  - t_sf / t_cdf: via the regularized incomplete beta function,
    computed with the continued-fraction algorithm from Numerical
    Recipes (betacf), same method scipy itself uses internally.
"""

from __future__ import annotations

import math

import numpy as np


def normal_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF, elementwise."""
    x = np.asarray(x, dtype=float)
    result = 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    return float(result) if result.ndim == 0 else result


def normal_ppf(p: np.ndarray | float) -> np.ndarray | float:
    """Inverse standard normal CDF (quantile function), elementwise.

    Acklam's algorithm: https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/
    """
    p_arr = np.atleast_1d(np.asarray(p, dtype=float))
    out = np.empty_like(p_arr)

    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]

    p_low = 0.02425
    p_high = 1 - p_low

    for i, pv in enumerate(p_arr):
        if pv <= 0.0:
            out[i] = -np.inf
            continue
        if pv >= 1.0:
            out[i] = np.inf
            continue
        if pv < p_low:
            q = math.sqrt(-2 * math.log(pv))
            x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
            )
        elif pv <= p_high:
            q = pv - 0.5
            r = q * q
            x = (
                (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
                * q
                / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
            )
        else:
            q = math.sqrt(-2 * math.log(1 - pv))
            x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
            )
        # One step of Halley's rational method refines to ~full double precision.
        e = 0.5 * math.erfc(-x / math.sqrt(2.0)) - pv
        u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2.0)
        x = x - u / (1.0 + x * u / 2.0)
        out[i] = x

    return float(out[0]) if np.isscalar(p) or np.ndim(p) == 0 else out


def _betacf(a: float, b: float, x: float, *, max_iter: int = 200, eps: float = 3e-14) -> float:
    """Continued-fraction evaluation for the incomplete beta function
    (Numerical Recipes ``betacf``)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf(x: np.ndarray | float, *, df: float) -> np.ndarray | float:
    """Student-t survival function: P(T > x) for T ~ t(df)."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x_arr)
    for i, xv in enumerate(x_arr):
        if not np.isfinite(xv):
            out[i] = 0.0 if xv > 0 else 1.0
            continue
        prob = 0.5 * _betainc(df / 2.0, 0.5, df / (df + xv * xv))
        out[i] = prob if xv > 0 else 1.0 - prob
    return float(out[0]) if np.isscalar(x) or np.ndim(x) == 0 else out


def t_cdf(x: np.ndarray | float, *, df: float) -> np.ndarray | float:
    """Student-t CDF: P(T <= x) for T ~ t(df)."""
    result = 1.0 - np.asarray(t_sf(x, df=df), dtype=float)
    return float(result) if np.isscalar(x) or np.ndim(x) == 0 else result
