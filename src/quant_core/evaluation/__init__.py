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

__all__ = [
    "annualized_return",
    "annualized_volatility",
    "calmar_ratio",
    "cross_sectional_ic",
    "cumulative_nav",
    "drawdown_series",
    "ic_decay",
    "ic_ir",
    "ic_mean",
    "ic_positive_ratio",
    "ic_std",
    "ic_summary",
    "log_returns",
    "max_consecutive_losses",
    "max_drawdown",
    "sharpe_ratio",
    "simple_returns",
    "sortino_ratio",
    "turnover",
    "win_rate",
]
