"""Block bootstrap resampling for autocorrelated time series.

Ports analysis_v2/evaluation/robustness/bootstrap.py::block_bootstrap_ic_test
and analysis_v2/core/ic_core.py::block_bootstrap_ic_test -- these turned out
to be the same algorithm duplicated verbatim in two files (a same-name,
two-file duplicate flagged in docs/migration/inventory.md B4), so this is
one port, not a reconciliation of two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.evaluation._stats import t_cdf


def block_bootstrap_mean(
    values: np.ndarray,
    *,
    block_size: int,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Moving-block bootstrap of the sample mean.

    Resamples ``values`` in contiguous blocks of ``block_size`` (rather
    than i.i.d. per-element resampling) so that autocorrelation in the
    original series is preserved in each bootstrap draw. Returns an array
    of ``n_bootstrap`` bootstrap sample means.

    Parameters
    ----------
    rng : numpy.random.Generator
        No default -- see docs/api-design.md section 6.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return np.array([])
    n_blocks = int(np.ceil(n / block_size))
    means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        start_indices = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        sample = np.concatenate([values[s : s + block_size] for s in start_indices])[:n]
        means[i] = np.mean(sample)
    return means


def block_bootstrap_ic_test(
    ic_series: pd.Series,
    *,
    block_size: int = 4,
    n_bootstrap: int = 1000,
    rng: np.random.Generator,
) -> dict:
    """Block-bootstrap significance test for an IC series' mean.

    Combines a parametric one-sample t-test (H0: mean(IC) <= 0, one-sided)
    with a nonparametric block-bootstrap p-value, so the two can be
    compared -- large disagreement between them is itself a useful signal
    that the IC series' autocorrelation structure is unusual.

    Parameters
    ----------
    rng : numpy.random.Generator
        No default -- see docs/api-design.md section 6.
    """
    clean = ic_series.dropna()
    n = len(clean)
    if n < 10:
        return {
            "mean_ic": float("nan"),
            "std_ic": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "bootstrap_p_value": float("nan"),
            "is_significant": False,
            "n_periods": n,
        }

    mean_ic = float(clean.mean())
    std_ic = float(clean.std())

    t_stat = mean_ic / (std_ic / np.sqrt(n) + 1e-8)
    p_value = float(1.0 - t_cdf(t_stat, df=n - 1))

    bootstrap_means = block_bootstrap_mean(
        clean.to_numpy(), block_size=block_size, n_bootstrap=n_bootstrap, rng=rng
    )
    bootstrap_p_value = float(np.mean(bootstrap_means <= 0))

    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "t_stat": t_stat,
        "p_value": p_value,
        "bootstrap_p_value": bootstrap_p_value,
        "is_significant": p_value < 0.1,
        "n_periods": n,
    }
