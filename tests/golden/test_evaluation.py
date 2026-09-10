"""Golden anchors for quant_core.evaluation.performance."""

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
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_annualized_return_arithmetic(series_factory):
    prices = series_factory(120, seed=301)
    returns = prices.pct_change().dropna()
    value = annualized_return(returns, periods_per_year=252, method="arithmetic")
    assert_golden("evaluation.ann_ret_arith", {"seed": 301}, value, rtol=RTOL, atol=ATOL)


def test_golden_annualized_return_geometric(series_factory):
    prices = series_factory(120, seed=301)
    returns = prices.pct_change().dropna()
    value = annualized_return(returns, periods_per_year=252, method="geometric")
    assert_golden("evaluation.ann_ret_geo", {"seed": 301}, value, rtol=RTOL, atol=ATOL)


def test_golden_annualized_volatility(series_factory):
    prices = series_factory(120, seed=301)
    returns = prices.pct_change().dropna()
    value = annualized_volatility(returns, periods_per_year=252)
    assert_golden("evaluation.ann_vol", {"seed": 301}, value, rtol=RTOL, atol=ATOL)


def test_golden_sharpe_both_methods(series_factory):
    prices = series_factory(120, seed=302)
    returns = prices.pct_change().dropna()
    assert_golden(
        "evaluation.sharpe_arith",
        {"seed": 302},
        sharpe_ratio(returns, periods_per_year=252, method="arithmetic"),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "evaluation.sharpe_geo",
        {"seed": 302},
        sharpe_ratio(returns, periods_per_year=252, method="geometric"),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_sortino(series_factory):
    prices = series_factory(120, seed=303)
    returns = prices.pct_change().dropna()
    value = sortino_ratio(returns, periods_per_year=252)
    assert_golden("evaluation.sortino", {"seed": 303}, value, rtol=RTOL, atol=ATOL)


def test_golden_max_drawdown_both_methods(series_factory):
    prices = series_factory(120, seed=304)
    returns = prices.pct_change().dropna()
    assert_golden(
        "evaluation.mdd_geo",
        {"seed": 304},
        max_drawdown(returns, method="geometric"),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "evaluation.mdd_arith",
        {"seed": 304},
        max_drawdown(returns, method="arithmetic"),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_calmar_ratio(series_factory):
    prices = series_factory(120, seed=305)
    returns = prices.pct_change().dropna()
    value = calmar_ratio(returns, periods_per_year=252)
    assert_golden("evaluation.calmar", {"seed": 305}, value, rtol=RTOL, atol=ATOL)


def test_golden_cumulative_nav(series_factory):
    prices = series_factory(60, seed=306)
    returns = prices.pct_change().dropna()
    nav = cumulative_nav(returns)
    assert_golden("evaluation.cumulative_nav", {"seed": 306}, nav, rtol=RTOL, atol=ATOL)


def test_golden_simple_and_log_returns(series_factory):
    prices = series_factory(120, seed=310)
    assert_golden(
        "evaluation.simple_returns", {"seed": 310}, simple_returns(prices), rtol=RTOL, atol=ATOL
    )
    assert_golden(
        "evaluation.log_returns", {"seed": 310}, log_returns(prices), rtol=RTOL, atol=ATOL
    )
    assert_golden(
        "evaluation.simple_returns_5d",
        {"seed": 310},
        simple_returns(prices, periods=5),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_drawdown_series(series_factory):
    prices = series_factory(120, seed=311)
    result = drawdown_series(prices)
    assert_golden("evaluation.drawdown_path", {"seed": 311}, result.series, rtol=RTOL, atol=ATOL)
    assert_golden(
        "evaluation.drawdown_summary",
        {"seed": 311},
        [result.max_drawdown, float(result.recovery_periods)],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_win_rate_and_loss_streak(series_factory):
    returns = series_factory(120, seed=312).pct_change().dropna()
    assert_golden("evaluation.win_rate", {"seed": 312}, win_rate(returns), rtol=RTOL, atol=ATOL)
    assert_golden(
        "evaluation.max_consecutive_losses",
        {"seed": 312},
        float(max_consecutive_losses(returns)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_turnover(panel_factory):
    # A weights history, not a raw factor panel: rows must be weights that
    # sum to 1 for the one-way turnover convention to mean anything.
    raw = panel_factory(20, 5, seed=313).abs()
    weights = raw.div(raw.sum(axis=1), axis=0)
    assert_golden("evaluation.turnover", {"seed": 313}, turnover(weights), rtol=RTOL, atol=ATOL)
