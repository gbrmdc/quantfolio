"""One private history per Streamlit session. Never use a process cache here."""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd
import requests

from src.data.market_data import PERIODS, MarketDataError, Snapshot, _align, normalize

LIMITS = dict(zip(PERIODS, (21, 63, 126, 252, 504, 1260, 2520)))
ERRORS = {
    401: "Invalid API key. Disconnect and try again.",
    403: "Your plan does not include this data.",
    429: "Provider quota reached. Check your Twelve Data dashboard before retrying.",
}


def history(symbol, period, key):
    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series",
            headers={"Authorization": "apikey " + key},
            params={
                "symbol": symbol,
                "interval": "1day",
                "country": "United States",
                "outputsize": LIMITS[period],
                "adjust": "all",
            },
            allow_redirects=False,
            timeout=(6, 18),
        )
        code = response.status_code
        if code == 200:
            payload = response.json()
            if payload.get("status") == "error":
                code = int(payload.get("code", 400))
        if code != 200:
            raise MarketDataError(
                ERRORS.get(code, f"Could not retrieve {symbol}. Check ticker and plan.")
            )
        meta = payload["meta"]
        if meta["currency"] != "USD" or meta["symbol"] != symbol or meta["interval"] != "1day":
            raise MarketDataError(f"Unexpected instrument, currency or interval for {symbol}.")
        raw = pd.DataFrame(payload["values"]).set_index("datetime")["close"].rename(symbol)
        return _align(raw.to_frame("Close").rename_axis("Date"), [symbol])[symbol]
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError, IndexError):
        pass
    raise MarketDataError(f"Network or response error for {symbol}. Please retry later.")


@dataclass
class Budget:
    recent: list = field(default_factory=list)
    day: str = ""
    used: int = 0

    def charge(self):
        now = time.monotonic()
        today = datetime.now(timezone.utc).date().isoformat()
        if self.day != today:
            self.day, self.used = today, 0
        self.recent = [t for t in self.recent if now - t < 60]
        if self.used >= 800:
            raise MarketDataError("Session daily limit reached. Resume after midnight UTC.")
        if len(self.recent) >= 8:
            wait = int(60 - (now - self.recent[0])) + 1
            raise MarketDataError(f"Minute limit reached. Resume in {wait} seconds.")
        self.recent.append(now)
        self.used += 1


@dataclass(repr=False)
class PrivateHistory:
    key: str
    period: str = ""
    series: dict = field(default_factory=dict)
    fetched: float = 0

    def load(self, symbols, period, budget):
        if period not in LIMITS:
            raise MarketDataError("Invalid period.")
        if self.period != period:
            self.period = period
            self.series.clear()
        self.series = {k: v for k, v in self.series.items() if k in symbols}
        for symbol in dict.fromkeys(symbols):
            if symbol not in self.series:
                budget.charge()
                self.series[symbol] = history(symbol, period, self.key)
                self.fetched = time.time()

    def snapshot(self, tickers, period):
        symbols = normalize(tickers)
        if period != self.period or not self.series.keys() >= set(symbols):
            raise MarketDataError("Load the selected symbols first.")
        aligned = pd.concat([self.series[s] for s in symbols], axis=1).sort_index()
        prices = aligned.dropna()
        if len(prices) < 2:
            raise MarketDataError("Fewer than two shared trading dates. Try another period.")
        return Snapshot(prices, self.fetched, False, len(aligned) - len(prices), aligned)
