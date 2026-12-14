"""quant_core.evaluation: performance, IC, significance, and similarity
statistics. See docs/domains/05-evaluation.md.
"""

from __future__ import annotations

from quant_core.evaluation.benchmark import (
    alpha_beta,
    capture_ratios,
    downside_deviation,
    information_ratio,
    recovery_time,
    relative_drawdown,
    rolling_beta,
    tail_ratio,
    treynor_ratio,
    ulcer_index,
)
from quant_core.evaluation.forward import forward_returns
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
from quant_core.evaluation.resampling import (
    block_bootstrap_ic_test,
    block_bootstrap_mean,
    permutation_test_mean,
)
from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    ic_significance,
    newey_west_tstat,
    probability_of_backtest_overfitting,
    split_bootstrap_overfit_probability,
)
from quant_core.evaluation.similarity import (
    effective_dimension,
    effective_number_of_bets,
    greedy_correlation_dedup,
    redundant_pairs,
)
from quant_core.evaluation.splitting import purged_kfold_split, walk_forward_split

__all__ = [
    "alpha_beta",
    "annualized_return",
    "annualized_volatility",
    "benjamini_hochberg",
    "block_bootstrap_ic_test",
    "block_bootstrap_mean",
    "calmar_ratio",
    "capture_ratios",
    "cross_sectional_ic",
    "cumulative_nav",
    "deflated_sharpe_ratio",
    "downside_deviation",
    "drawdown_series",
    "effective_dimension",
    "effective_number_of_bets",
    "forward_returns",
    "greedy_correlation_dedup",
    "ic_decay",
    "ic_ir",
    "ic_mean",
    "ic_positive_ratio",
    "ic_significance",
    "ic_std",
    "ic_summary",
    "information_ratio",
    "log_returns",
    "max_consecutive_losses",
    "max_drawdown",
    "newey_west_tstat",
    "permutation_test_mean",
    "probability_of_backtest_overfitting",
    "purged_kfold_split",
    "recovery_time",
    "redundant_pairs",
    "relative_drawdown",
    "rolling_beta",
    "sharpe_ratio",
    "simple_returns",
    "sortino_ratio",
    "split_bootstrap_overfit_probability",
    "tail_ratio",
    "treynor_ratio",
    "turnover",
    "ulcer_index",
    "walk_forward_split",
    "win_rate",
]
