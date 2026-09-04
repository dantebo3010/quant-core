"""quant_core.evaluation: performance, IC, significance, and similarity
statistics. See docs/domains/05-evaluation.md.
"""

from __future__ import annotations

from quant_core.evaluation.ic import (
    cross_sectional_ic,
    ic_decay,
    ic_ir,
    ic_mean,
    ic_positive_ratio,
    ic_std,
    ic_summary,
)
from quant_core.evaluation.performance import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    cumulative_nav,
    drawdown_series,
    log_returns,
    max_consecutive_losses,
    max_drawdown,
    sharpe_ratio,
    simple_returns,
    sortino_ratio,
    turnover,
    win_rate,
)
from quant_core.evaluation.resampling import block_bootstrap_ic_test, block_bootstrap_mean
from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    ic_significance,
    newey_west_tstat,
    probability_of_backtest_overfitting,
)

__all__ = [
    "annualized_return",
    "annualized_volatility",
    "benjamini_hochberg",
    "block_bootstrap_ic_test",
    "block_bootstrap_mean",
    "calmar_ratio",
    "cross_sectional_ic",
    "cumulative_nav",
    "deflated_sharpe_ratio",
    "drawdown_series",
    "ic_decay",
    "ic_ir",
    "ic_mean",
    "ic_positive_ratio",
    "ic_significance",
    "ic_std",
    "ic_summary",
    "log_returns",
    "max_consecutive_losses",
    "max_drawdown",
    "newey_west_tstat",
    "probability_of_backtest_overfitting",
    "sharpe_ratio",
    "simple_returns",
    "sortino_ratio",
    "turnover",
    "win_rate",
]
