import numpy as np
import pandas as pd
import pytest

from src.analytics.returns import analyze, daily_returns
from src.data.market_data import get_prices


def sample():
    r = np.tile([.1, -.1], 15)
    return pd.DataFrame({"A": np.r_[100, 100 * (1 + r).cumprod()],
                         "B": np.r_[100, 100 * (1 - r).cumprod()]},
                        index=pd.bdate_range("2025-01-02", periods=31))


def test_amzn_lab_rounded_prices():
    prices = pd.DataFrame({"AMZN": [172.86, 172.50, 173.79]})
    simple, log = daily_returns(prices)
    # The lab prints prices to cents, but computes with full precision.
    np.testing.assert_allclose(log.AMZN, [-.0020761, .0074476], atol=6e-5)
    np.testing.assert_allclose(np.expm1(log), simple, atol=1e-12)


def test_gap():
    simple, log = daily_returns(pd.DataFrame({"A": [1, 2, 3, 4], "B": [2, None, 4, 5]}))
    assert list(simple.index) == list(log.index) == [3]


def test_short_window():
    with pytest.raises(ValueError, match="30"):
        analyze(sample().iloc[:-1])


def test_growth():
    a = analyze(sample()).summary.loc["A"]
    assert a["Cumulative"] == pytest.approx(.99**15 - 1)
    assert a["Annualized growth"] == pytest.approx(.99**126 - 1)
    assert a["Annualized arithmetic mean"] == pytest.approx(0, abs=1e-12)


def test_risk():
    result = analyze(sample())
    variance = .01 * 30 / 29 * 252
    assert result.covariance.loc["A", "B"] == pytest.approx(-variance)
    assert result.correlation.loc["A", "B"] == pytest.approx(-1)
    assert result.summary.loc["A", "Annualized volatility"] == pytest.approx(variance**.5)


def test_cache_preserves_missing_dates(tmp_path):
    p = sample()
    p.iloc[5, 0] = np.nan
    db = tmp_path / "cache.sqlite"
    get_prices(["A", "B"], "1y", db=db, fetch=lambda *_: pd.concat({"Close": p}, axis=1))
    hit = get_prices(["A", "B"], "1y", db=db, fetch=None)
    assert hit.cached and len(hit.prices) == 30
    assert len(daily_returns(hit.aligned)[0]) == 28


def test_order():
    with pytest.raises(ValueError):
        daily_returns(sample().iloc[::-1])


def test_constant():
    result = analyze(sample().assign(C=1))
    assert pd.isna(result.correlation.loc["C", "A"])
