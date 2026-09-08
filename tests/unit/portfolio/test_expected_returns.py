from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.expected_returns import (
    black_litterman_posterior,
    ewma_expected_return,
    historical_mean_return,
)


def test_historical_mean_return_hand_computed():
    returns = np.array([[0.01, 0.02], [0.02, -0.01], [0.03, 0.03]])
    result = historical_mean_return(returns, periods_per_year=252)
    expected = returns.mean(axis=0) * 252
    np.testing.assert_allclose(result, expected)


def test_ewma_expected_return_weights_recent_more():
    # A late large positive return should pull the EWMA mean up more than
    # the simple historical mean.
    returns = np.array([[-0.01], [-0.01], [-0.01], [0.05]])
    ewma = ewma_expected_return(returns, halflife=1.0, periods_per_year=1)
    hist = historical_mean_return(returns, periods_per_year=1)
    assert ewma[0] > hist[0]


def test_ewma_expected_return_constant_series_matches_historical():
    returns = np.full((10, 2), 0.01)
    ewma = ewma_expected_return(returns, halflife=3.0, periods_per_year=1)
    hist = historical_mean_return(returns, periods_per_year=1)
    np.testing.assert_allclose(ewma, hist)


def test_black_litterman_posterior_no_views_returns_equilibrium():
    sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
    w_mkt = np.array([0.6, 0.4])
    pi = 2.5 * sigma @ w_mkt
    result = black_litterman_posterior(
        w_mkt,
        sigma,
        risk_aversion=2.5,
        views_matrix=np.zeros((0, 2)),
        views_returns=np.zeros(0),
        views_uncertainty=np.zeros(0),
        tau=0.05,
    )
    np.testing.assert_allclose(result, pi)


def test_black_litterman_posterior_strong_confident_view_pulls_toward_it():
    sigma = np.array([[0.04, 0.0], [0.0, 0.04]])
    w_mkt = np.array([0.5, 0.5])
    # A very confident view that asset 0 returns 0.5 (way above equilibrium).
    result = black_litterman_posterior(
        w_mkt,
        sigma,
        risk_aversion=2.5,
        views_matrix=np.array([[1.0, 0.0]]),
        views_returns=np.array([0.5]),
        views_uncertainty=np.array([1e-8]),
        tau=0.05,
    )
    assert result[0] == pytest.approx(0.5, abs=1e-3)


def test_black_litterman_posterior_rejects_shape_mismatch():
    sigma = np.eye(2)
    w_mkt = np.array([0.5, 0.5])
    with pytest.raises(ValueError):
        black_litterman_posterior(
            w_mkt,
            sigma,
            risk_aversion=1.0,
            views_matrix=np.array([[1.0, 0.0, 0.0]]),
            views_returns=np.array([0.1]),
            views_uncertainty=np.array([0.1]),
            tau=0.05,
        )
