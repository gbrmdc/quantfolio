"""Fully invested long-only optimization using annual arithmetic moments."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def optimize(mean, covariance, *, risk_free=None):
    """Minimize variance, or maximize positive Sharpe when a rate is supplied."""
    names = mean.index
    n = len(names)
    if (
        not n
        or not names.is_unique
        or any(
            not axis.is_unique or set(axis) != set(names)
            for axis in (covariance.index, covariance.columns)
        )
    ):
        raise ValueError("Check ticker labels.")
    mu = mean.to_numpy(dtype=float)
    cov = covariance.loc[names, names].to_numpy(dtype=float)
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Non-finite inputs.")
    if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("Invalid covariance matrix.")
    scale = np.max(np.abs(cov))
    if scale == 0:
        raise ValueError("No measurable variation in this sample.")
    q = cov / scale
    target = np.ones(n)
    start = target / n
    if risk_free is not None:
        excess = mu - risk_free
        if not np.isfinite(excess).all() or excess.max() <= 0:
            raise ValueError("No positive excess mean. Positive Sharpe optimization unavailable.")
        # Fix scaled excess return at one, minimize variance, then normalize.
        target = excess / excess.max()
        start = np.zeros(n)
        start[target.argmax()] = 1.0

    result = minimize(
        lambda x: float(x @ q @ x),
        start,
        jac=lambda x: 2 * q @ x,
        method="SLSQP",
        bounds=[(0, None)] * n,
        constraints=[{"type": "eq", "fun": lambda x: target @ x - 1, "jac": lambda x: target}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    x = result.x
    if (
        not result.success
        or not np.isfinite(x).all()
        or x.min() < -1e-8
        or abs(target @ x - 1) > 1e-7
    ):
        raise ValueError(f"Optimization failed. {result.message}")
    w = np.maximum(x, 0)
    w /= w.sum()
    if risk_free is not None and w @ cov @ w <= 1e-20:
        raise ValueError("Sharpe is undefined at zero volatility.")
    return pd.Series(w, index=names, name="Weight")
