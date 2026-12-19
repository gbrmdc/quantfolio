"""Stable fictional price paths, independent of symbol order or other visitors."""

from zlib import crc32

import numpy as np
import pandas as pd

from src.data.market_data import MarketDataError, Snapshot, normalize
from src.optimization.guided import SECTORS

LENGTH = {"1mo": 21, "3mo": 63, "6mo": 126, "1y": 252, "2y": 504, "5y": 1260, "10y": 2520}


def demo_prices(tickers, period):
    symbols = normalize(tickers)
    if period not in LENGTH:
        raise MarketDataError("Unsupported period.")
    dates = pd.bdate_range(end="2025-10-31", periods=2520)
    # Reproduce the README example for its last 1,000 observations.
    names = [*SECTORS.values(), "SPY", "MSFT", "AAPL", "NVDA"]
    rng = np.random.default_rng(42)
    factor = rng.normal(0.00065, 0.008, (1000, 1))
    recent = factor * rng.uniform(0.65, 1.3, len(names)) + rng.normal(0, 0.009, (1000, len(names)))
    before = rng.normal(0.0003, 0.008, 1520)
    paths = {}
    for symbol in symbols:
        local = np.random.default_rng(crc32(symbol.encode()))
        if symbol in names:
            last = recent[:, names.index(symbol)]
        else:
            last = factor[:, 0] * local.uniform(0.65, 1.3) + local.normal(0, 0.009, 1000)
        first = before * local.uniform(0.65, 1.3) + local.normal(0, 0.009, len(before))
        # Join the earlier history to a base of 100 at the preceding close.
        prefix = np.r_[-np.cumsum(first[:0:-1])[::-1], 0.0]
        paths[symbol] = 100 * np.exp(np.r_[prefix, np.cumsum(last)])
    frame = pd.DataFrame(paths, index=dates).tail(LENGTH[period])
    return Snapshot(frame, dates[-1].tz_localize("UTC").timestamp(), False, 0, frame)
