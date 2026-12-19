"""Walk-forward portfolio simulation on shared adjusted closes."""

import numpy as np
import pandas as pd

from src.analytics.returns import YEAR
from src.optimization.guided import GuidedError
from src.optimization.markowitz import optimize


def backtest(
    prices,
    benchmark,
    *,
    window=126,
    months=3,
    bps=10,
    capital=10000,
    rate=0,
    custom=None,
    mandate=None,
):
    """Fit through the preceding close, trade at today's close, then earn returns."""
    if (
        not isinstance(window, int)
        or window < 2
        or months not in (1, 3, 6)
        or not 0 <= bps <= 1000
        or not np.isfinite([capital, rate]).all()
        or capital <= 0
    ):
        raise ValueError("Check window, frequency, costs, initial capital and rate.")
    if (
        prices.empty
        or not prices.columns.is_unique
        or "_proxy" in prices.columns
        or any(
            not isinstance(obj.index, pd.DatetimeIndex)
            or not obj.index.is_unique
            or not obj.index.is_monotonic_increasing
            or obj.index.hasnans
            for obj in (prices, benchmark)
        )
    ):
        raise ValueError("Use unique tickers and ordered trading dates.")
    joint = prices.join(benchmark.rename("_proxy"), how="inner").dropna()
    if len(joint) < window + 3:
        raise ValueError(
            f"Need {window + 3} shared closes. Found {len(joint)}. "
            "Choose a longer history or shorter training window."
        )
    if not np.isfinite(joint.values).all() or (joint <= 0).any().any():
        raise ValueError("Prices must be positive and finite.")
    dates = joint.index
    returns = joint.pct_change(fill_method=None).iloc[1:]
    changes = returns.to_numpy()
    names = prices.columns
    equal = np.full(len(names), 1 / len(names))
    fixed = {"Equal weight": equal}
    if custom is not None:
        w = pd.Series(custom, dtype=float).reindex(names).to_numpy()
        if (
            len(custom) != len(names)
            or (w < 0).any()
            or not np.isclose(w.sum(), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("Check custom weights.")
        fixed["Custom"] = w
    label = f"Benchmark ({benchmark.name})"
    models = [*fixed, "Minimum variance", "Maximum Sharpe", label]
    if mandate is not None:
        models.insert(-1, "Guided")
    start = window + 1
    equity = np.full((len(dates) - start, len(models)), float(capital))
    holdings = {}
    records = []
    last = None
    for i in range(start, len(dates) - 1):
        today = dates[i]
        period = (today.year, (today.month - 1) // months)
        if period != last:
            # returns[k] ends at dates[k+1]. Exclude the execution close.
            train = returns.iloc[i - window - 1 : i - 1, :-1]
            mean, cov = train.mean() * YEAR, train.cov() * YEAR
            targets = fixed.copy()
            if mandate is not None:
                try:
                    targets["Guided"] = mandate.solve(mean, cov).to_numpy()
                except GuidedError as exc:
                    raise GuidedError(f"{today.date()} · {exc}") from exc
            reasons = {}
            for strategy, rf in [("Minimum variance", None), ("Maximum Sharpe", rate)]:
                try:
                    targets[strategy] = optimize(mean, cov, risk_free=rf).to_numpy()
                except ValueError as exc:
                    reasons[strategy] = str(exc)
                    targets[strategy] = holdings.get(strategy, equal)
            if last is None:
                targets[label] = np.ones(1)
            last = period
        else:
            targets = {}
        for j, model in enumerate(models):
            value = equity[i - start, j]
            if model in targets:
                target = targets[model]
                initial = model not in holdings
                turnover = 1.0 if initial else np.abs(target - holdings[model]).sum() / 2
                cost = value * turnover * bps / 10000
                action = "Entry" if initial else "Rebalance"
                if model in reasons:
                    action = "Equal fallback" if initial else "Hold"
                records.append(
                    {
                        "Date": today,
                        "Strategy": model,
                        "Action": action,
                        "Reason": reasons.get(model, ""),
                        "Training start": dates[i - window - 1],
                        "Training end": dates[i - 1],
                        "Turnover": turnover,
                        "Cost USD": cost,
                        **({} if model == label else dict(zip(names, target))),
                    }
                )
                value -= cost
                holdings[model] = target
            change = changes[i, -1:] if model == label else changes[i, :-1]
            grown = holdings[model] * (1 + change)
            gross = grown.sum()
            equity[i - start + 1, j] = value * gross
            holdings[model] = grown / gross

    paths = pd.DataFrame(equity, index=dates[start:], columns=models)
    log = pd.DataFrame(records)
    net = paths.pct_change(fill_method=None).iloc[1:]
    summary = (
        pd.DataFrame(
            {
                "Ending USD": paths.iloc[-1],
                "Net return": paths.iloc[-1] / capital - 1,
                "Annual volatility": net.std() * np.sqrt(YEAR),
                "Max drawdown": (1 - paths / paths.cummax()).max(),
                "Turnover ex entry": log.groupby("Strategy")["Turnover"].sum() - 1,
                "Costs USD": log.groupby("Strategy")["Cost USD"].sum(),
            }
        )
        .reindex(models)
        .rename_axis("Strategy")
    )
    return summary, paths, log
