from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

from src.analytics.risk import risk_report
from src.reporting.pdf import TITLES, build_pdf


def inputs(n=1):
    dates = pd.bdate_range("2024-01-02", periods=41)
    tickers = [f"ETF{i}" for i in range(n)]
    daily = pd.DataFrame({"Custom": np.tile([0.01, -0.02], 20)}, index=dates[1:])
    risk, dd = risk_report(daily)
    curves = ((1 + daily).cumprod() * 10000).reindex(dates, fill_value=10000)
    comparison = pd.DataFrame(
        {
            "Annual mean": [-1.26],
            "Annual volatility": [0.24],
            "Sharpe": [np.nan],
            "Ending value": [curves.iloc[-1, 0]],
        },
        index=["Custom"],
    )
    return dict(
        mode="Custom",
        capital=10000,
        risk_free=0.04,
        confidence=95,
        correlation=pd.DataFrame(np.eye(n), index=tickers, columns=tickers),
        targets=pd.DataFrame({"Custom": [1 / n] * n}, index=tickers),
        comparison=comparison,
        curves=curves,
        risk=risk,
        drawdowns=dd.reindex(dates, fill_value=0),
        source="Synthetic test prices",
    )


@pytest.fixture(scope="module")
def pdf():
    return PdfReader(BytesIO(build_pdf(**inputs())))


def test_all_sections(pdf):
    assert len(pdf.pages) == 12
    for page, title in zip(pdf.pages, TITLES):
        assert title in page.extract_text()


def test_bookmarks(pdf):
    assert [item.title for item in pdf.outline] == TITLES


def test_navigation(pdf):
    for i, page in enumerate(pdf.pages):
        links = [a.get_object() for a in page["/Annots"]]
        assert sum("/Dest" in a for a in links) == (11 if i == 0 else 1)


def test_linkedin_footer(pdf):
    url = "https://www.linkedin.com/in/gbrmdc/"
    for page in pdf.pages:
        text = " ".join(page.extract_text().split())
        assert f"created by Gabriel Milani - {url}" in text
        actions = [a.get_object()["/A"] for a in page["/Annots"] if "/A" in a.get_object()]
        assert len(actions) == 1
        assert actions[0]["/S"] == "/URI" and actions[0]["/URI"] == url


@pytest.mark.parametrize(
    "index, expected",
    [
        (4, "Frontier unavailable"),
        (6, "Market statistics unavailable"),
        (9, "No walk-forward results"),
    ],
)
def test_unavailable_sections(pdf, index, expected):
    assert expected in pdf.pages[index].extract_text()


def test_maximum_basket():
    reader = PdfReader(BytesIO(build_pdf(**inputs(20), sample=True)))
    assert all("SYNTHETIC DATA" in page.extract_text() for page in reader.pages)
    assert "ETF19" in reader.pages[2].extract_text()


def test_undefined_sharpe(pdf):
    assert "N/A" in pdf.pages[5].extract_text()


def test_missing_strategy():
    args = inputs()
    args["mode"] = "Missing"
    with pytest.raises(ValueError):
        build_pdf(**args)
