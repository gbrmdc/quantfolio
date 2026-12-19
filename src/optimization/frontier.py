"""Long-only risk/return map using annual arithmetic moments."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.optimization.markowitz import optimize


def risk_map(mean, covariance, *, points=41, samples=2000, seed=42):
    """Return frontier and random portfolios with matching ticker weights."""
    if points < 2 or samples < 1:
        raise ValueError("Choose at least two targets and one simulation.")
    low = optimize(mean, covariance).to_numpy()
    names = mean.index
    mu = mean.to_numpy(dtype=float)
    cov = covariance.loc[names, names].to_numpy(dtype=float)
    q = cov / np.abs(cov).max()
    # Among assets tied for highest mean, use the lowest variance mix.
    top = names[mu == mu.max()]
    sub = covariance.loc[top, top]
    high = np.zeros_like(low)
    if np.any(sub.to_numpy()):
        high[mu == mu.max()] = optimize(mean.loc[top], sub)
    else:
        high[mu == mu.max()] = 1 / len(top)

    rows = [low]
    if mu.max() - low @ mu > 1e-12:
        scaled = (mu - mu.min()) / np.ptp(mu)
        a = np.vstack([np.ones(len(mu)), scaled])
        for fraction in np.linspace(0, 1, points)[1:-1]:
            start = (1 - fraction) * low + fraction * high
            b = a @ start
            fit = minimize(
                lambda w: w @ q @ w,
                start,
                jac=lambda w: 2 * q @ w,
                bounds=[(0, 1)] * len(mu),
                method="SLSQP",
                constraints={"type": "eq", "fun": lambda w: a @ w - b, "jac": lambda w: a},
                options={"ftol": 1e-12, "maxiter": 500},
            )
            if not fit.success or not np.allclose(a @ fit.x, b, atol=1e-8, rtol=0):
                raise ValueError(f"Frontier optimization failed. {fit.message}")
            rows.append(fit.x)
        rows.append(high)
        # Singular covariance can give several means at the same minimum risk.
        rows = [w for w, nxt in zip(rows, rows[1:]) if nxt @ q @ nxt - w @ q @ w > 1e-12] + [high]

    def summarize(weights):
        variance = np.einsum("ij,ij->i", weights @ cov, weights)
        frame = pd.DataFrame(weights, columns=names)
        frame.insert(0, "Annual mean", weights @ mu)
        frame.insert(0, "Annual volatility", np.sqrt(variance.clip(min=0)))
        return frame

    random = np.random.default_rng(seed).dirichlet(np.ones(len(mu)), samples)
    return summarize(np.array(rows)), summarize(random)
