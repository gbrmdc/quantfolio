"""Illustrative equity sector mandates. Inputs use annual arithmetic moments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SECTORS = {
    "Communication services": "XLC",
    "Consumer discretionary": "XLY",
    "Consumer staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health care": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real estate": "XLRE",
    "Technology": "XLK",
    "Utilities": "XLU",
}
# Relative risk aversion, default volatility ceiling and per-fund cap (%).
PROFILES = {"Conservative": (12, 15, 15), "Moderate": (6, 22, 25), "Aggressive": (3, 35, 40)}
HORIZONS = {"Under 3 years": 1.5, "3–7 years": 1.0, "Over 7 years": 0.75}


class GuidedError(ValueError):
    pass


@dataclass(frozen=True)
class Mandate:
    profile: str
    horizon: str
    volatility: float
    cap: float
    preferred: tuple = ()
    floor: float = 0.0

    @property
    def penalty(self):
        return PROFILES[self.profile][0] * HORIZONS[self.horizon]

    def solve(self, mean, covariance):
        names = mean.index
        if (
            self.profile not in PROFILES
            or self.horizon not in HORIZONS
            or not 0 < self.volatility <= 1
            or not 0 <= self.floor <= self.cap <= 1
            or not set(self.preferred).issubset(names)
        ):
            raise GuidedError("Check profile, preferred funds and weight limits.")
        if not len(names) or len(names) * self.cap < 1 - 1e-10:
            raise GuidedError("The caps cannot fund 100%. Raise the cap or include more sectors.")
        low = names.isin(self.preferred).astype(float) * self.floor
        if low.sum() > 1 + 1e-10:
            raise GuidedError("Preferred weights exceed 100%. Reduce the minimum.")
        mu = mean.to_numpy(dtype=float)
        q = covariance.loc[names, names].to_numpy(dtype=float)
        if (
            not names.is_unique
            or not np.isfinite(mu).all()
            or not np.isfinite(q).all()
            or not np.allclose(q, q.T)
            or np.linalg.eigvalsh(q).min() < -1e-9
        ):
            raise GuidedError("Invalid annual estimates.")
        room = self.cap - low
        start = low + room * (1 - low.sum()) / max(room.sum(), 1e-12)

        def variance(w):
            return float(w @ q @ w)

        constraints = [
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}
        ]

        def solve_from(x, objective, gradient):
            fit = minimize(
                objective,
                x,
                jac=gradient,
                method="SLSQP",
                bounds=list(zip(low, np.full(len(names), self.cap))),
                constraints=constraints,
                options={"ftol": 1e-11, "maxiter": 500},
            )
            w = fit.x
            if (
                not fit.success
                or not np.isfinite(w).all()
                or abs(w.sum() - 1) > 1e-10
                or (w < low - 1e-9).any()
                or w.max() > self.cap + 1e-9
            ):
                raise GuidedError(f"Could not verify a feasible allocation. {fit.message}")
            return w

        minimum = solve_from(start, variance, lambda w: 2 * q @ w)
        limit = self.volatility**2
        if variance(minimum) > limit + 1e-10:
            raise GuidedError(
                f"Lowest estimated volatility with these weights is "
                f"{np.sqrt(variance(minimum)):.2%}, above {self.volatility:.2%}. "
                "Review exclusions, preferred weights or the volatility limit."
            )
        constraints.append(
            {"type": "ineq", "fun": lambda w: limit - variance(w), "jac": lambda w: -2 * q @ w}
        )
        chosen = solve_from(
            minimum,
            lambda w: self.penalty * variance(w) / 2 - mu @ w,
            lambda w: self.penalty * q @ w - mu,
        )
        if variance(chosen) > limit + 1e-9:
            raise GuidedError("Volatility ceiling could not be verified.")
        return pd.Series(chosen, index=names, name="Weight")
