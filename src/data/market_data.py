"""Adjusted daily closes for a user-selected basket of US stocks and ETFs."""

import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = ("1mo", "3mo", "6mo", "1y", "2y", "5y", "10y")
DB = Path(__file__).resolve().parents[2] / "data" / "market.sqlite"


class MarketDataError(Exception):
    pass


@dataclass
class Snapshot:
    prices: pd.DataFrame
    fetched_at: float
    cached: bool
    dropped_dates: int
    aligned: pd.DataFrame


def normalize(tickers):
    symbols = list(dict.fromkeys(t.strip().upper() for t in tickers))
    if not 1 <= len(symbols) <= 20:
        raise MarketDataError("Select 1 to 20 distinct symbols.")
    for symbol in symbols:
        if not re.fullmatch(r"[A-Z][A-Z0-9]{0,9}(-[A-Z])?", symbol):
            raise MarketDataError(f"Invalid ticker format: {symbol!r}. Try AAPL or BRK-B.")
    return symbols


def download(symbols, period):
    import yfinance as yf

    return yf.download(
        symbols,
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="column",
        multi_level_index=True,
        progress=False,
        timeout=12,
    )


def _align(raw, symbols):
    if raw is None or raw.empty or "Close" not in raw:
        raise MarketDataError("No prices returned. Check the symbols or try again later.")
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close = close.reindex(columns=symbols).apply(pd.to_numeric, errors="coerce")
    close = close.where(np.isfinite(close) & (close > 0))
    missing = close.columns[close.isna().all()].tolist()
    if missing:
        raise MarketDataError(
            "No usable prices for " + ", ".join(missing) + ". Check the symbols or retry later."
        )
    close.index = pd.to_datetime(close.index, errors="coerce")
    valid = close.loc[close.index.notna()].sort_index()
    valid = valid.loc[~valid.index.duplicated(keep="last")]
    if len(valid.dropna()) < 2:
        raise MarketDataError("Fewer than two shared trading dates. Try another period.")
    return valid


def clean_prices(raw, symbols):
    valid = _align(raw, symbols).dropna()
    return valid, len(raw) - len(valid)


def get_prices(tickers, period, *, refresh=False, db=DB, fetch=download):
    symbols = normalize(tickers)
    if period not in PERIODS:
        raise MarketDataError("Unsupported period.")
    key = "adjusted-daily-v2|" + period + "|" + ",".join(sorted(symbols))
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS snapshots
                     (id TEXT PRIMARY KEY, fetched REAL, dropped INTEGER, payload TEXT)""")
        row = conn.execute(
            "SELECT fetched, dropped, payload FROM snapshots WHERE id=?", (key,)
        ).fetchone()
        if not refresh and row and 0 <= time.time() - row[0] < 3600:
            prices = pd.read_csv(StringIO(row[2]), index_col=0, parse_dates=[0])[symbols]
            return Snapshot(prices.dropna(), row[0], True, row[1], prices)
        try:
            raw = fetch(symbols, period)
        except Exception as exc:
            raise MarketDataError("Market provider unavailable. Please retry.") from exc
        prices = _align(raw, symbols)
        dropped = len(raw) - len(prices.dropna())
        now = time.time()
        with conn:
            conn.execute("DELETE FROM snapshots WHERE fetched <= ?", (now - 3600,))
            conn.execute(
                "INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?, ?)",
                (key, now, dropped, prices.to_csv()),
            )
        return Snapshot(prices.dropna(), now, False, dropped, prices)
