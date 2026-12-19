"""One-day loss estimates and path-dependent portfolio statistics."""

from statistics import NormalDist

import numpy as np
import pandas as pd

from src.analytics.returns import YEAR


def risk_report(daily, confidence=95, annual_target=0.0):
    """Use simple returns, integer confidence in percent and a decimal target."""
    if confidence not in (95, 99) or not np.isfinite(annual_target):
        raise ValueError("Choose 95 or 99 and a finite annual target.")
    if (
        daily.empty
        or len(daily) < 2
        or not daily.columns.is_unique
        or not daily.index.is_unique
        or not daily.index.is_monotonic_increasing
        or not np.isfinite(daily.to_numpy()).all()
        or (daily < -1).any().any()
    ):
        raise ValueError("Use complete, ordered simple returns of at least -100%.")

    # Empirical inverse CDF and integral over exactly the worst tail mass.
    losses = np.sort(-daily.to_numpy(dtype=float), axis=0)[::-1]
    mass = len(daily) * (100 - confidence) / 100
    count = int(np.ceil(mass))
    weights = np.ones(count)
    weights[-1] = mass - (count - 1)
    historical = losses[count - 1]
    expected_shortfall = weights @ losses[:count] / mass
    normal = NormalDist()
    z = normal.inv_cdf(confidence / 100)
    sigma = daily.std(ddof=1)
    mean = daily.mean()

    wealth = (1 + daily).cumprod()
    drawdown = wealth / wealth.cummax().clip(lower=1) - 1
    depth = -drawdown.min()
    growth = wealth.iloc[-1] ** (YEAR / len(daily)) - 1
    shortfall = (daily - annual_target / YEAR).clip(upper=0)
    downside = np.sqrt(YEAR * shortfall.pow(2).mean())
    report = pd.DataFrame(
        {
            "Historical VaR": historical,
            "Historical CVaR": expected_shortfall,
            "Normal VaR": z * sigma - mean,
            "Normal CVaR": normal.pdf(z) * sigma * 100 / (100 - confidence) - mean,
            "Max drawdown": depth.abs(),
            "Downside deviation": downside,
            "Sortino": (mean * YEAR - annual_target) / downside.where(downside > 1e-12),
            "Calmar": growth / depth.where(depth > 1e-12),
        },
        index=daily.columns,
    ).rename_axis("Strategy")
    return report, drawdown
