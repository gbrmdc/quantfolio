"""Fully invested, long-only portfolios with constant target weights."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analytics.returns import YEAR


@dataclass
class Portfolio:
    allocation: pd.DataFrame
    daily: pd.Series
    wealth: pd.Series
    annual_mean: float
    annual_volatility: float


def equal_weights(assets):
    if not len(assets):
        raise ValueError("Select at least one asset.")
    return pd.Series(1 / len(assets), index=assets, name="Weight")


def moments(mean, covariance, weights):
    """Mean and volatility in the input period. Pandas aligns labels."""
    variance = float(weights @ covariance @ weights)
    if not np.isfinite(variance) or variance < -1e-12:
        raise ValueError("Invalid portfolio variance.")
    return float(weights @ mean), float(np.sqrt(max(0, variance)))


def build_portfolio(returns, capital, weights=None):
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Enter positive starting capital.")
    if (
        len(returns) < 2
        or returns.empty
        or not returns.columns.is_unique
        or not returns.index.is_unique
        or not returns.index.is_monotonic_increasing
        or not np.isfinite(returns.to_numpy()).all()
        or (returns < -1).any().any()
    ):
        raise ValueError("Provide at least two complete, ordered simple returns.")
    assets = returns.columns
    w = equal_weights(assets) if weights is None else pd.Series(weights, dtype=float)
    if not w.index.is_unique or set(w.index) != set(assets):
        raise ValueError("Provide exactly one weight per selected ticker.")
    w = w.reindex(assets)
    if not np.isfinite(w).all() or not w.between(0, 1).all():
        raise ValueError("Weights must be between 0% and 100%.")
    if not np.isclose(w.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError(f"Weights total {w.sum():.2%}. Adjust them to 100%.")
    mu, sigma = moments(returns.mean() * YEAR, returns.cov() * YEAR, w)
    daily = (returns @ w).rename("Simple return")
    wealth = (capital * (1 + daily).cumprod()).rename("Value (USD)")
    allocation = pd.DataFrame({"Weight": w, "Target USD": capital * w})
    allocation.index.name = "Ticker"
    return Portfolio(allocation, daily, wealth, mu, sigma)
