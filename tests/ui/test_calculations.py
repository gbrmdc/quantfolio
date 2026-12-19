"""Check that cache hits save work without mixing portfolios."""

from unittest.mock import Mock

import pandas as pd
import pytest

from src.optimization.guided import Mandate
from src.ui import calculations as calc


@pytest.fixture
def inputs(monkeypatch):
    calc._run.clear()
    calc.cached_frontier.clear()
    prices = pd.DataFrame({"A": [1.0, 2.0], "B": [2.0, 1.0]})
    benchmark = prices.A.rename("SPY")
    mock = Mock(return_value=prices.copy())
    monkeypatch.setattr(calc, "backtest", mock)
    yield prices, benchmark, mock
    calc._run.clear()
    calc.cached_frontier.clear()


def test_repeated_run_returns_independent_copy(inputs):
    prices, benchmark, mock = inputs
    result = calc.cached_backtest(prices, benchmark)
    result.iloc[0, 0] = 100
    again = calc.cached_backtest(prices.copy(), benchmark.copy())
    assert mock.call_count == 1
    assert again.iloc[0, 0] == 1


def test_identical_series_with_distinct_tickers(inputs):
    prices, benchmark, mock = inputs
    for name in ("SPY", "QQQ"):
        calc.cached_backtest(prices, benchmark.rename(name))
    assert mock.call_count == 2


def test_price_change(inputs):
    prices, benchmark, mock = inputs
    calc.cached_backtest(prices, benchmark)
    prices.loc[0, "B"] += 1
    calc.cached_backtest(prices, benchmark)
    assert mock.call_count == 2


def test_trading_cost_and_profile(inputs):
    prices, benchmark, mock = inputs
    for profile, fee in [("Moderate", 10), ("Moderate", 10), ("Moderate", 25), ("Aggressive", 25)]:
        mandate = Mandate(profile, "3–7 years", 0.3, 0.6)
        calc.cached_backtest(prices, benchmark, mandate=mandate, bps=fee)
    assert mock.call_count == 3


def test_sampling_settings(inputs, monkeypatch):
    prices, _, _ = inputs
    mock = Mock(return_value=prices.copy())
    monkeypatch.setattr(calc, "risk_map", mock)
    for count, seed in [(500, 42), (500, 42), (500, 1), (1000, 1)]:
        calc.cached_frontier(prices.mean(), prices.cov(), samples=count, seed=seed)
    assert mock.call_count == 3
