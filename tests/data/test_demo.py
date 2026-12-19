from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data import market_data
from src.data.demo import demo_prices


def test_independent_prices():
    basket = demo_prices(["SPY", "AAPL", "V"], "10y").prices
    for name in basket:
        single = demo_prices([name], "1y").prices
        pd.testing.assert_series_equal(single[name], basket[name].tail(252))


def test_demo_matches_readme():
    sample = demo_prices(["AAPL", "MSFT", "NVDA", "SPY"], "1y")
    daily = sample.prices.pct_change().dropna().mean(axis=1)
    assert 10000 * (1 + daily).prod() == pytest.approx(11055.81, abs=0.005)


def test_invalid_period():
    with pytest.raises(market_data.MarketDataError):
        demo_prices(["SPY"], "bad")


def test_demo_never_requests_quotes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected provider call")

    monkeypatch.setattr(market_data, "get_prices", forbidden)
    path = Path(__file__).resolve().parents[2] / "demo.py"
    ui = AppTest.from_file(str(path), default_timeout=45).run()
    assert not ui.exception and len(ui.tabs) == 7
    ui.sidebar.text_input[-1].set_value("QQQ").run()
    ui.sidebar.radio[0].set_value("Guided").run()
    assert not ui.exception
    assert any("All prices are simulated" in el.value for el in ui.info)
    assert ui.tabs[-1].button
