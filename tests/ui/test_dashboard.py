"""Offline smoke tests for the dashboard and report handoff."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.data import market_data
from src.optimization.guided import SECTORS
from src.reporting import pdf
from src.ui.dashboard import SECTIONS


@pytest.fixture
def dashboard(monkeypatch):
    names = [*SECTORS.values(), "AAPL", "MSFT", "NVDA", "SPY"]
    changes = np.random.default_rng(42).normal(0.0006, 0.01, (215, len(names)))
    prices = pd.DataFrame(
        100 * np.exp(changes.cumsum(axis=0)),
        columns=names,
        index=pd.bdate_range("2022-01-03", periods=len(changes)),
    )

    def fetch(assets, period, **kwargs):
        data = prices.loc[:, assets]
        if period == "1mo":
            data = data.tail(20)
        return market_data.Snapshot(data, 1, True, 0, data)

    monkeypatch.setattr(market_data, "get_prices", fetch)
    path = Path(__file__).resolve().parents[2] / "app.py"
    ui = AppTest.from_file(str(path), default_timeout=45).run()
    return ui.sidebar.selectbox[0].set_value("Yahoo Finance")


def test_overview(dashboard):
    ui = dashboard.run()
    assert not ui.exception
    assert all(field.label != "API key" for field in ui.sidebar.text_input)
    assert [tab.label for tab in ui.tabs] == SECTIONS
    assert [m.label for m in ui.tabs[0].metric] == [
        "Ending value",
        "Total return",
        "Annual volatility",
        "Max drawdown",
    ]
    assert ui.tabs[0].metric[0].value == ui.tabs[1].metric[0].value


def test_short_period(dashboard):
    ui = dashboard.run()
    ui.sidebar.selectbox[1].set_value("1mo").run()
    assert not ui.exception
    assert any("Market analytics" in msg.value for msg in ui.info)
    assert not ui.tabs[-1].button


def test_guided_report(dashboard, monkeypatch):
    output = []
    generate = pdf.build_pdf

    def capture(**kwargs):
        assert kwargs["mode"] == "Guided"
        output.append(generate(**kwargs))
        return output[-1]

    monkeypatch.setattr(pdf, "build_pdf", capture)
    ui = dashboard.run()
    ui.sidebar.radio[0].set_value("Guided").run()
    ui.tabs[-1].button[0].click().run()
    assert not ui.exception
    reader = PdfReader(BytesIO(output[0]))
    assert len(reader.pages) == 12
    for page in reader.pages:
        assert "created by Gabriel Milani" in page.extract_text()
        assert any(
            link.get_object().get("/A", {}).get("/URI") == "https://www.linkedin.com/in/gbrmdc/"
            for link in page["/Annots"]
        )
