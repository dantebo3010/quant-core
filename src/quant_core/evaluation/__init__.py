"""quant_core.evaluation: performance, IC, significance, and similarity
statistics. See docs/domains/05-evaluation.md.
"""

from __future__ import annotations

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
    "cumulative_nav",
    "drawdown_series",
    "log_returns",
    "max_consecutive_losses",
    "max_drawdown",
    "sharpe_ratio",
    "simple_returns",
    "sortino_ratio",
    "turnover",
    "win_rate",
]
