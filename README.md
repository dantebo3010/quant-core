# quant-core

**The SciPy of Quantitative Research & Validation.**

[中文文档](README.zh-CN.md) · [Documentation](docs/index.md) · [Numerical Comparison](docs/numerical-comparison.md) · [Benchmarks](docs/benchmarks.md) · [Changelog](CHANGELOG.md)

`quant-core` is a lightweight, zero-I/O, stateless Python library of auditable mathematical and statistical primitives for quantitative research, factor engineering, risk modeling, portfolio optimization, and overfitting-resistant evaluation.

- **Pure Python wheel, minimal footprint**: depends only on `numpy` and `pandas` (with `cvxpy` optional for convex solvers). Zero C compilation, zero broker/database I/O, zero framework lock-in.
- **Zero silent semantic traps**: financial conventions that routinely diverge across research codebases—such as `periods_per_year`, `winsorize(method=...)`, `min_observations`, `ddof`, and random seeds—are explicit parameters with no hidden defaults.
- **Immutable & axis-polymorphic**: inputs are never mutated in place, and time-series / indicator operators satisfy `f(panel)[col] == f(panel[col])` identically across `pd.Series` and `pd.DataFrame`.
- **Auditable 6-layer verification**: 1,994+ automated tests spanning unit tests, Hypothesis mathematical property tests, independent oracle differential tests (TA-Lib, SciPy, statsmodels, scikit-learn, empyrical-reloaded), frozen golden numerical anchors, end-to-end integration tests, and large-panel benchmarks.

## Installation

```bash
pip install quant-core

# With convex portfolio optimization solvers (cvxpy)
pip install "quant-core[solver]"
```

Requires Python 3.11+, NumPy 1.26–2.4, and pandas 2.2.x.

## Core Modules (248 Audited Public Functions)

| Module | Scope |
| :--- | :--- |
| `quant_core.evaluation` | Cross-sectional IC family, performance ratios (`sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `max_drawdown`), statistical significance & anti-overfitting (`deflated_sharpe_ratio`, `probability_of_backtest_overfitting`, `newey_west_tstat`, `benjamini_hochberg`, block bootstrap, `purged_kfold_split`, `walk_forward_split`) |
| `quant_core.factors` | Cross-sectional processing (`cross_rank`, `cross_zscore`, `winsorize`, `demean`, `quantile_bucket`), group/regression neutralization, factor combination, and fundamental report-period arithmetic (TTM, YoY, quarterly) |
| `quant_core.timeseries` | Point-in-time (PIT) disclosure masks, survivorship-aware dynamic universe masks, trading-session shifts, and split/dividend adjustment |
| `quant_core.risk` | Ledoit-Wolf & constant-correlation shrinkage, EWMA/Newey-West/eigenfactor covariance, PSD projection (`project_psd`), VaR/CVaR, factor exposure, and risk contribution |
| `quant_core.portfolio` | Minimum variance, maximum Sharpe, mean-variance, risk budgeting, HRP, Black-Litterman posterior, score-to-weight transforms, volatility targeting, and weight validation |
| `quant_core.indicators` | 80 axis-polymorphic technical & rolling operators (including Qlib-compatible `qlib_*` operators and Wilder/seeded smoothing), differential-tested against TA-Lib |
| `quant_core.signals` | Crossovers, thresholds, top-K / long-short quantile selection, holding-period & debounce filters, and `AlphaOutput` combination |
| `quant_core.backtest` | Vectorized weight-to-NAV backtesting (`backtest_weights`, `rebalance_backtest`) and equity-curve path reconciliation |
| `quant_core.execution` | Rebalance sizing, ADV participation limits, and Almgren-Chriss-style slippage/impact/capacity models |
| `quant_core.attribution` | Brinson performance attribution and multi-factor return attribution |
| `quant_core.market_rules` | Optional market-microstructure constraints (limit-up/down, suspension, lot-size rounding, T+N settlement) |

## Quickstart

```python
import numpy as np
import pandas as pd
from quant_core.evaluation import cross_sectional_ic, deflated_sharpe_ratio, sharpe_ratio
from quant_core.factors import cross_zscore, winsorize

rng = np.random.default_rng(42)
dates = pd.bdate_range("2022-01-03", periods=252)
symbols = [f"S{i:03d}" for i in range(50)]

raw_factor = pd.DataFrame(rng.standard_normal((252, 50)), index=dates, columns=symbols)
fwd_returns = pd.DataFrame(rng.normal(0.0005, 0.02, (252, 50)), index=dates, columns=symbols)

# 1. Explicit winsorization & z-score (inputs remain untouched)
clean_factor = cross_zscore(winsorize(raw_factor, method="mad", mad_n=3.0), ddof=1)

# 2. Vectorized cross-sectional Rank IC with explicit minimum-observation guard
daily_ic = cross_sectional_ic(clean_factor, fwd_returns, method="rank", min_observations=10)

# 3. Performance & anti-overfitting validation (explicit annualization)
strat_returns = fwd_returns.mean(axis=1)
sr = sharpe_ratio(strat_returns, periods_per_year=252)
dsr = deflated_sharpe_ratio(strat_returns.to_numpy(), n_trials=20)
```

## Large-Panel Performance (2,500 Days × 5,000 Stocks = 12.5M Cells)

Pure Python + NumPy/pandas throughput on a 10-year full-market daily panel (see [docs/benchmarks.md](docs/benchmarks.md)):

| Operator | Wall Time | Throughput |
| :--- | :---: | :---: |
| `factors.cross_zscore` | 2.811 s | 4.45 M cells/s |
| `factors.winsorize(method="quantile")` | 3.779 s | 3.31 M cells/s |
| `evaluation.cross_sectional_ic(method="pearson")` | 6.689 s | 1.87 M cells/s |
| `backtest.backtest_weights(lag=1)` | 6.915 s | 1.81 M cells/s |
| `indicators.qlib_mean(window=20)` | 7.256 s | 1.72 M cells/s |
| `factors.winsorize(method="mad")` | 10.259 s | 1.22 M cells/s |

## Versioning & Numerical Stability

`quant-core` follows strict semantic versioning extended to **numerical semantics** (see [docs/versioning.md](docs/versioning.md)): any change that alters the numerical output for identical inputs is treated as a breaking change, gated by frozen golden JSON anchors and `docs/api-snapshot.txt`.

## License

MIT License — see [LICENSE](LICENSE).
