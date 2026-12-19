import numpy as np
import pandas as pd
import pytest

from src.analytics.benchmark import capm, matched_returns
from src.analytics.returns import YEAR, daily_returns

dates = pd.bdate_range("2024-01-01", periods=80)
market = pd.Series(np.tile([0.01, -0.008, 0.004, -0.003], 20), index=dates)
prices = (1 + market).cumprod().to_frame("A")
daily, _ = daily_returns(prices)


def test_same_as_benchmark():
    row = capm(market.to_frame("P"), market, 0.04).loc["P"]
    assert row.Beta == pytest.approx(1)
    assert row["Jensen's alpha"] == pytest.approx(0)
    assert row["Tracking error"] == 0
    assert np.isnan(row["Information ratio"])


def test_known_alpha_beta():
    p = 0.04 / YEAR + 1.5 * (market - 0.04 / YEAR) + 0.02 / YEAR
    row = capm(p.to_frame("P"), market, 0.04).loc["P"]
    assert row.Beta == pytest.approx(1.5)
    assert row["Jensen's alpha"] == pytest.approx(0.02)
    assert row["CAPM return"] == pytest.approx(0.04 + 1.5 * (market.mean() * YEAR - 0.04))


def test_negative_exposure():
    row = capm((-market).to_frame("P"), market, 0).loc["P"]
    assert row.Correlation == pytest.approx(-1)
    assert row["R²"] == pytest.approx(1)


def test_active_risk():
    active = pd.Series(np.tile([0.002, -0.001], 40), index=dates)
    row = capm((market + active).to_frame("P"), market, 0).loc["P"]
    te = active.std() * np.sqrt(YEAR)
    assert row["Tracking error"] == pytest.approx(te)
    assert row["Information ratio"] == pytest.approx(active.mean() * YEAR / te)


def test_constant_portfolio():
    row = capm(market.to_frame("P") * 0, market, 0.02).loc["P"]
    assert row.Beta == 0
    assert np.isnan(row.Correlation) and np.isnan(row["R²"])


def test_constant_market():
    with pytest.raises(ValueError, match="variation"):
        capm(market.to_frame(), market * 0, 0.04)


def test_missing_benchmark_date():
    p, m, start = matched_returns(prices, prices.A.drop(dates[5]), daily)
    assert start == dates[0]
    assert p.index.equals(m.index) and len(m) == 77
    assert dates[5] not in m and dates[6] not in m


def test_missing_asset_date():
    subset = prices.drop(dates[5])
    p, m, _ = matched_returns(subset, prices.A, daily_returns(subset)[0])
    assert dates[6] not in p.index
    np.testing.assert_allclose(p.A, m)


def test_short_overlap():
    with pytest.raises(ValueError, match="shared"):
        matched_returns(prices, prices.A.iloc[-30:], daily)


def test_mismatched_dates():
    with pytest.raises(ValueError, match="matching"):
        capm(market.to_frame(), market.iloc[::-1], 0.03)
