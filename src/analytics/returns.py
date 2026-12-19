"""Asset-level estimates. Inputs are adjusted daily prices, outputs are decimals."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR = 252
MIN_RETURNS = 30


@dataclass
class Analytics:
    simple: pd.DataFrame
    log: pd.DataFrame
    summary: pd.DataFrame
    covariance: pd.DataFrame
    correlation: pd.DataFrame


def daily_returns(prices):
    if prices.empty or not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Provide unique dates in chronological order.")
    if not prices.columns.is_unique:
        raise ValueError("Duplicate assets.")
    p = prices.astype(float)
    p = p.where((p > 0) & np.isfinite(p))
    # Keep gaps during differencing so neither adjacent interval is used.
    simple = p.div(p.shift(1)).sub(1)
    log = np.log(p).diff()
    keep = (np.isfinite(simple) & np.isfinite(log)).all(axis=1)
    return simple.loc[keep], log.loc[keep]


def analyze(prices):
    simple, log = daily_returns(prices)
    if len(simple) < MIN_RETURNS:
        raise ValueError(
            f"{len(simple)} complete returns available. "
            f"Choose a longer period for at least {MIN_RETURNS}."
        )
    summary = pd.DataFrame(
        {
            "Cumulative": (1 + simple).prod() - 1,
            "Annualized growth": np.expm1(YEAR * log.mean()),
            "Annualized arithmetic mean": YEAR * simple.mean(),
            "Annualized volatility": simple.std(ddof=1) * np.sqrt(YEAR),
            "Annualized mean log return": YEAR * log.mean(),
        }
    )
    return Analytics(simple, log, summary, simple.cov() * YEAR, simple.corr())
