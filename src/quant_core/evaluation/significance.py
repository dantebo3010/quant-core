"""Statistical significance tests for IC and Sharpe-like statistics.

Consolidates analysis_v2/core/ic_core.py (ic_significance,
ic_newey_west_tstat), analysis_v2/evaluation/statistics/significance/dsr.py
(compute_dsr), and analysis_v2/evaluation/statistics/robustness/pbo.py
(compute_pbo) -- see docs/migration/inventory.md B4.

Built entirely on quant_core.evaluation._stats (pure numpy normal/t
distributions) rather than scipy.stats, per docs/migration/technical-spec.md
section 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.evaluation._stats import normal_cdf, normal_ppf, t_cdf


def ic_significance(ic_series: pd.Series) -> tuple[float, float]:
    """One-sample t-test that mean(IC) == 0. Returns (t_stat, p_value).

    p_value is two-sided. Matches
    analysis_v2/core/ic_core.py::ic_significance(return_t_stat=True).
    """
    valid = ic_series.dropna()
    n = len(valid)
    if n <= 1:
        return 0.0, 1.0
    mean_ic = float(valid.mean())
    std_ic = float(valid.std(ddof=1))
    if std_ic < 1e-15:
        return (0.0, 1.0) if mean_ic == 0 else (np.inf if mean_ic > 0 else -np.inf, 0.0)
    se = std_ic / np.sqrt(n)
    t_stat = mean_ic / se
    p_value = float(2.0 * (1.0 - t_cdf(abs(t_stat), df=n - 1)))
    return float(t_stat), p_value


def newey_west_tstat(ic_series: pd.Series, *, maxlags: int | None = None) -> tuple[float, float]:
    """Newey-West HAC-corrected t-test that mean(IC) == 0.

    Corrects the standard error for autocorrelation in the IC series
    (important since IC series computed on overlapping forward-return
    windows are serially correlated by construction). Returns
    (t_stat, p_value), two-sided.

    Parameters
    ----------
    maxlags : int | None
        Number of autocorrelation lags to include. Defaults to
        ``ceil(n ** 0.25)`` (source's own default rule of thumb).
    """
    valid = ic_series.dropna()
    n = len(valid)
    if n < 2:
        return 0.0, 1.0
    if maxlags is None:
        maxlags = int(np.ceil(n**0.25))
    maxlags = min(maxlags, n - 1)

    mean_ic = float(valid.mean())
    residuals = (valid - mean_ic).to_numpy()
    var_hat = float(np.mean(residuals**2))
    for lag in range(1, maxlags + 1):
        cov_lag = float(np.mean(residuals[lag:] * residuals[:-lag]))
        if np.isnan(cov_lag):
            continue
        weight = 1.0 - lag / (maxlags + 1)
        var_hat += 2.0 * weight * cov_lag

    if var_hat <= 0:
        return 0.0, 1.0
    se = np.sqrt(var_hat / n)
    if se == 0:
        return 0.0, 1.0
    t_stat = mean_ic / se
    p_value = float(2.0 * (1.0 - t_cdf(abs(t_stat), df=n - 1)))
    return float(t_stat), p_value


def deflated_sharpe_ratio(
    sample: np.ndarray | pd.Series, *, n_trials: int = 1
) -> tuple[float, float]:
    """Deflated Sharpe Ratio (Bailey & de Prado, 2014).

    Corrects a Sharpe-like statistic (here, mean/std of any per-period
    series -- an IC series or a return series) for the inflation caused
    by having tried ``n_trials`` independent strategies/parameterizations
    and reporting only the best one. Returns (z_score, p_value); z_score
    is a deflated significance statistic, not an annualized ratio.

    Parameters
    ----------
    n_trials : int
        Number of independent trials the reported statistic was selected
        from. 1 (default) skips the multiple-testing correction and
        reduces to a plain z-test that the mean is nonzero.
    """
    values = np.asarray(sample, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n < 10:
        return 0.0, 1.0

    mean_val = float(np.mean(values))
    std_val = float(np.std(values, ddof=1))
    if std_val < 1e-10:
        return 0.0, 1.0

    sr = mean_val / std_val

    if n_trials <= 1:
        z = sr * np.sqrt(n)
        p = float(2.0 * (1.0 - normal_cdf(abs(z))))
        return float(z), p

    euler_gamma = 0.5772
    inv_n = 1.0 / n_trials
    z_max_coarse = float(normal_ppf(1 - inv_n))
    z_max_fine = float(normal_ppf(1 - inv_n * np.exp(-1)))
    e_max_z = (1 - euler_gamma) * z_max_coarse + euler_gamma * z_max_fine

    std_sr = 1.0 / np.sqrt(n - 1)
    adjusted_sr = (sr - e_max_z * std_sr) / std_sr
    z_score = adjusted_sr
    p_value = float(1.0 - normal_cdf(z_score))
    return float(z_score), p_value


def probability_of_backtest_overfitting(
    ic_series: pd.Series,
    *,
    oos_ratio: float = 0.3,
    n_bootstrap: int = 2000,
    rng: np.random.Generator,
) -> dict:
    """Probability of Backtest Overfitting (Lopez de Prado & Lewis, 2019),
    bootstrap variant.

    Splits ``ic_series`` into an in-sample prefix and out-of-sample
    suffix, then bootstraps each half independently to estimate how often
    a bootstrap draw looks better in-sample but worse out-of-sample than
    the real split -- the overfitting signature.

    Parameters
    ----------
    ic_series : pd.Series
        Already-computed IC series (e.g. from
        :func:`quant_core.evaluation.ic.cross_sectional_ic`). Unlike the
        source, this does not compute IC internally from factor/return
        panels -- IC computation is quant_core.evaluation.ic's job, not
        this function's.
    rng : numpy.random.Generator
        No default -- see docs/api-design.md section 6.

    Returns
    -------
    dict
        ``pbo`` in [0, 1] (lower = less likely overfit) plus supporting
        evidence (`real_is_ic`, `real_oos_ic`, `oos_ic_drop`, counts).
        Returns ``{"pbo": 0.5, "error": ...}`` when there is not enough
        data to split meaningfully -- 0.5 signals "uninformative", not
        "definitely overfit".
    """
    valid = ic_series.dropna()
    n = len(valid)
    if n < 30:
        return {"pbo": 0.5, "error": f"too few IC values: {n}, need >= 30"}

    split_idx = int(n * (1 - oos_ratio))
    is_vals = valid.iloc[:split_idx].to_numpy()
    oos_vals = valid.iloc[split_idx:].to_numpy()
    if len(is_vals) < 10 or len(oos_vals) < 5:
        return {
            "pbo": 0.5,
            "error": f"split too small: IS={len(is_vals)}, OOS={len(oos_vals)}",
        }

    real_is_ic = float(np.mean(is_vals))
    real_oos_ic = float(np.mean(oos_vals))

    n_is, n_oos = len(is_vals), len(oos_vals)
    overfit_count = 0
    for _ in range(n_bootstrap):
        boot_is = float(np.mean(rng.choice(is_vals, size=n_is, replace=True)))
        boot_oos = float(np.mean(rng.choice(oos_vals, size=n_oos, replace=True)))
        if boot_is >= real_is_ic and boot_oos < real_oos_ic:
            overfit_count += 1

    pbo = overfit_count / n_bootstrap
    ic_drop = real_is_ic - real_oos_ic

    return {
        "pbo": float(pbo),
        "real_is_ic": real_is_ic,
        "real_oos_ic": real_oos_ic,
        "oos_ic_drop": ic_drop,
        "oos_ic_decay": float(ic_drop / max(abs(real_is_ic), 1e-10)),
        "n_bootstrap": n_bootstrap,
        "n_overfit": overfit_count,
        "n_is_periods": n_is,
        "n_oos_periods": n_oos,
    }


def benjamini_hochberg(p_values: np.ndarray, *, alpha: float = 0.1) -> dict:
    """Benjamini-Hochberg false-discovery-rate correction for multiple
    hypothesis tests.

    Parameters
    ----------
    p_values : array-like of float
        Raw p-values, one per hypothesis (e.g. one per candidate factor).
    alpha : float
        Target false discovery rate.

    Returns
    -------
    dict
        ``rejected`` (bool array, same order as input, True = significant
        after correction), ``adjusted_p_values``, ``n_significant``.

    Notes
    -----
    ``adjusted_p_values`` intentionally matches the source formula
    ``p_(i) * n / i`` applied elementwise, **not** the textbook BH-adjusted
    p-value (``running minimum of p_(k) * n / k for k >= i``, which
    guarantees the adjusted values are non-decreasing in sorted order).
    The source (both
    ``analysis_v2/evaluation/robustness/bootstrap.py::benjamini_hochberg_correction``
    and its differential-test counterpart) does not apply that
    monotonicity step, so this port doesn't either -- per
    docs/migration/plan.md's extraction discipline, a numerical
    improvement over the source is a decision to make explicitly during
    migration, not something to slip in silently while porting.
    ``rejected`` is unaffected by this (it's derived from the BH
    threshold step, which does apply the correct max-k rule) -- only the
    *reported* adjusted p-value for a rejected-but-not-largest-rejected
    hypothesis can come out non-monotone, i.e. a lower-ranked p-value
    can show a numerically larger "adjusted" value than one ranked above
    it, which is misleading if read as your usual FDR-controlled p-value.
    """
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return {"adjusted_p_values": np.array([]), "rejected": np.array([], dtype=bool), "n_significant": 0}

    sorted_idx = np.argsort(p_arr)
    sorted_p = p_arr[sorted_idx]

    bh_threshold = np.arange(1, n + 1) / n * alpha
    rejected_sorted = sorted_p <= bh_threshold
    if rejected_sorted.any():
        max_k = np.where(rejected_sorted)[0].max()
        rejected_sorted[: max_k + 1] = True

    rejected = np.zeros(n, dtype=bool)
    rejected[sorted_idx] = rejected_sorted

    adjusted = np.empty(n, dtype=float)
    for i, orig_idx in enumerate(sorted_idx):
        adjusted[orig_idx] = min(1.0, sorted_p[i] * n / (i + 1))

    return {
        "adjusted_p_values": adjusted,
        "rejected": rejected,
        "n_significant": int(rejected.sum()),
    }
