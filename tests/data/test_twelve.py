from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from src.data import market_data, twelve
from src.data.demo import demo_prices
from src.data.twelve import Budget, MarketDataError, PrivateHistory, history


def response(code=200, **fields):
    return SimpleNamespace(status_code=code, json=lambda: fields)


def test_header_and_alignment(monkeypatch):
    get = Mock(
        return_value=response(
            meta=dict(currency="USD", symbol="AAPL", interval="1day"),
            values=[dict(datetime="2025-01-03", close="2"), dict(datetime="2025-01-02", close="1")],
        )
    )
    monkeypatch.setattr(requests, "get", get)
    assert history("AAPL", "1y", "sensitive").tolist() == [1, 2]
    opts = get.call_args.kwargs
    assert opts["headers"]["Authorization"] == "apikey sensitive"
    assert "sensitive" not in str(opts["params"]) + str(get.call_args.args)
    assert not opts["allow_redirects"] and opts["params"]["adjust"] == "all"
    assert opts["timeout"] and opts["params"]["outputsize"] == 252


@pytest.mark.parametrize(
    "reply",
    [
        response(401),
        response(403),
        response(429),
        response(302),
        response(503),
        response(status="error", code="429", message="sensitive"),
        response(meta={"currency": "EUR"}),
        response(),
        requests.Timeout("sensitive"),
    ],
)
def test_sanitized_errors(reply, monkeypatch, caplog):
    monkeypatch.setattr(requests, "get", Mock(side_effect=[reply]))
    with pytest.raises(MarketDataError) as err:
        history("AAPL", "1y", "sensitive")
    assert "sensitive" not in str(err.value) + caplog.text


def fake(symbol, period, key):
    return demo_prices([symbol], period).prices[symbol]


def test_resume(monkeypatch):
    get = Mock(side_effect=fake)
    monkeypatch.setattr(twelve, "history", get)
    client = PrivateHistory("sensitive")
    assert "sensitive" not in repr(client)
    budget = Budget()
    tickers = list("ABCDEFGHI") + ["A"]
    with pytest.raises(MarketDataError, match="Minute"):
        client.load(tickers, "1y", budget)
    assert len(client.series) == 8
    with pytest.raises(MarketDataError):
        client.snapshot(tickers, "1y")
    budget.recent = [v - 61 for v in budget.recent]
    client.load(tickers, "1y", budget)
    assert client.snapshot(tickers, "1y").prices.shape == (252, 9)
    assert get.call_count == 9
    budget.used = 800
    with pytest.raises(MarketDataError, match="daily"):
        client.load(["A"], "2y", budget)
    budget.day = "2001-01-01"
    client.load(["A"], "2y", budget)
    assert budget.used == 1 and get.call_count == 10
    with pytest.raises(MarketDataError):
        client.load(["A"], "bad", budget)


def app():
    return AppTest.from_file(
        str(Path(__file__).resolve().parents[2] / "demo.py"), default_timeout=60
    ).run()


def test_public_default(monkeypatch):
    monkeypatch.delenv("QUANTFOLIO_PUBLIC_BYOK", raising=False)
    ui = app()
    assert not ui.exception and len(ui.tabs) == 7
    assert ui.sidebar.selectbox[0].value == "Demo"
    assert ui.sidebar.selectbox[0].options == ["Demo", "Twelve Data"]
    assert not any(el.label == "API key" for el in ui.text_input)


@pytest.mark.parametrize("flag", ["0", "invalid"])
def test_public_disable(monkeypatch, flag):
    monkeypatch.setenv("QUANTFOLIO_PUBLIC_BYOK", flag)
    ui = app()
    assert not ui.exception and not any(el.label == "Data source" for el in ui.sidebar.selectbox)
    assert not any(el.label == "API key" for el in ui.text_input)


def button(ui, label):
    return next(b for b in ui.button if b.label == label).click().run()


def test_private_sessions(monkeypatch):
    from src.ui import calculations

    monkeypatch.delenv("QUANTFOLIO_PUBLIC_BYOK", raising=False)
    get = Mock(side_effect=fake)
    monkeypatch.setattr(twelve, "history", get)
    monkeypatch.setattr(market_data, "get_prices", Mock(side_effect=AssertionError))
    first, second = app(), app()
    for name in ("cached_frontier", "cached_backtest"):
        monkeypatch.setattr(calculations, name, Mock(side_effect=AssertionError))
    for ui in [first, second]:
        assert ui.sidebar.selectbox[0].options == ["Demo", "Twelve Data"]
        ui.sidebar.selectbox[0].set_value("Twelve Data").run()
        assert not ui.exception and not ui.tabs
        assert ui.sidebar.text_input[0].label == "API key"
    for ui, key in [(first, "first-secret"), (second, "second-secret")]:
        ui.text_input(key="td_input").set_value(key)
        button(ui, "Connect and load")
        assert not ui.exception and len(ui.tabs) == 7
        assert ui.session_state["td_history"].key == key
        assert not any(
            x.label
            in (
                "Download daily returns",
                "Download growth comparison",
                "Download drawdowns",
                "Download backtest equity",
            )
            for x in ui.get("download_button")
        )
        ui.run()
    assert get.call_count == 8
    assert first.session_state["td_history"] is not second.session_state["td_history"]
    button(first, "Disconnect and clear")
    assert "td_history" not in first.session_state and not first.tabs
    assert "td_history" in second.session_state
    monkeypatch.undo()
    second.sidebar.selectbox[0].set_value("Demo").run()
    assert "td_history" not in second.session_state
