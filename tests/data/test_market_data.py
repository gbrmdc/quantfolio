from unittest.mock import Mock, patch

import pandas as pd
import pytest

from src.data.market_data import MarketDataError, clean_prices, get_prices, normalize


def sample():
    frame = pd.DataFrame({"AAPL": [10, 11, 12], "SPY": [20, None, 25]},
                         index=pd.date_range("2026-01-05", periods=3))
    return pd.concat({"Close": frame}, axis=1)


def test_normalize():
    assert normalize([" aapl", "AAPL", "brk-b"]) == ["AAPL", "BRK-B"]


@pytest.mark.parametrize("symbols", [[], ["bad!"], [""]])
def test_bad_input(symbols):
    with pytest.raises(MarketDataError):
        normalize(symbols)


def test_common_dates():
    prices, dropped = clean_prices(sample(), ["AAPL", "SPY"])
    assert dropped == 1
    assert prices["AAPL"].tolist() == [10, 12]


def test_missing_asset():
    with pytest.raises(MarketDataError, match="XYZ"):
        clean_prices(sample(), ["AAPL", "XYZ"])


def test_too_few_dates():
    with pytest.raises(MarketDataError):
        clean_prices(sample().iloc[:2], ["SPY"])


def test_cache(tmp_path):
    fetch = Mock(return_value=sample())
    options = dict(db=tmp_path / "test.sqlite", fetch=fetch)
    first = get_prices(["AAPL", "SPY"], "1y", **options)
    second = get_prices(["SPY", "AAPL"], "1y", **options)
    assert not first.cached and second.cached and fetch.call_count == 1
    assert list(second.prices) == ["SPY", "AAPL"]
    assert second.prices.iloc[-1].tolist() == [25, 12]
    get_prices(["SPY", "AAPL"], "1y", refresh=True, **options)
    assert fetch.call_count == 2


def test_expiry(tmp_path):
    options = dict(db=tmp_path / "test.sqlite", fetch=Mock(return_value=sample()))
    with patch("src.data.market_data.time.time", return_value=100):
        get_prices(["AAPL"], "1y", **options)
    with patch("src.data.market_data.time.time", return_value=3700):
        assert not get_prices(["AAPL"], "1y", **options).cached


def test_failure(tmp_path):
    with pytest.raises(MarketDataError, match="unavailable"):
        get_prices(["SPY"], "1y", db=tmp_path / "test.sqlite",
                   fetch=Mock(side_effect=TimeoutError))
