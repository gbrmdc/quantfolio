"""Historical single-factor analysis with a constant arithmetic risk-free rate."""

import numpy as np
import pandas as pd

from src.analytics.returns import MIN_RETURNS, YEAR, daily_returns

EPS = 1e-12


def matched_returns(prices, benchmark, portfolios):
    """Match both boundaries of each interval, including dates unique to the proxy."""
    joint = prices.join(benchmark.rename("_market"), how="outer").sort_index()
    returns, _ = daily_returns(joint)
    shared = returns.index.intersection(portfolios.dropna().index, sort=False)
    if len(shared) < MIN_RETURNS:
        raise ValueError(
            f"Only {len(shared)} shared returns. Choose a longer period "
            f"or a benchmark with at least {MIN_RETURNS} matching intervals."
        )
    start = joint.index[joint.index.get_loc(shared[0]) - 1]
    return portfolios.loc[shared], returns.loc[shared, "_market"], start


def capm(portfolios, market, risk_free):
    """Annual arithmetic statistics from matched daily simple returns."""
    if (
        len(market) < MIN_RETURNS
        or not portfolios.index.equals(market.index)
        or not market.index.is_unique
        or not np.isfinite(risk_free)
        or not np.isfinite(portfolios.to_numpy()).all()
        or not np.isfinite(market.to_numpy()).all()
    ):
        raise ValueError("Provide complete, matching returns and a finite annual rate.")
    sigma = market.std()
    if sigma <= EPS:
        raise ValueError("Benchmark has no measurable variation. Choose another ticker.")
    beta = portfolios.apply(lambda series: series.cov(market)) / sigma**2
    corr = (beta * sigma / portfolios.std().where(portfolios.std() > EPS)).clip(-1, 1)
    implied = risk_free + beta * (market.mean() * YEAR - risk_free)
    active = portfolios.sub(market, axis=0)
    tracking = (active.std() * np.sqrt(YEAR)).where(lambda s: s > EPS, 0.0)
    return pd.DataFrame(
        {
            "Annual mean": portfolios.mean() * YEAR,
            "CAPM return": implied,
            "Jensen's alpha": portfolios.mean() * YEAR - implied,
            "Beta": beta,
            "Correlation": corr,
            "R²": corr**2,
            "Tracking error": tracking,
            "Information ratio": active.mean() * YEAR / tracking.where(tracking > 0),
        }
    ).rename_axis("Strategy")
