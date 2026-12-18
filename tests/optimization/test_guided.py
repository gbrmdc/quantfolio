from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.analytics.backtest import backtest
from src.optimization.guided import Mandate, GuidedError

base = Mandate("Moderate", "3–7 years", .30, .6)
mu = pd.Series({"A": .12, "B": .08, "C": .04})
cov = pd.DataFrame(np.eye(3)*.04, index=mu.index, columns=mu.index)


def test_closed_form():
    w = base.solve(mu, cov)
    np.testing.assert_allclose(w, [.5, 1/3, 1/6], atol=1e-5)


def test_caps_and_floor():
    w = replace(base, cap=.4, preferred=("C",), floor=.32).solve(mu, cov)
    assert w.C >= .32 - 1e-8 and w.max() <= .40000001
    assert w.sum() == pytest.approx(1)


def test_covariance_alignment():
    pd.testing.assert_series_equal(base.solve(mu, cov), base.solve(mu, cov.iloc[::-1, ::-1]))


def test_binding_volatility():
    w = replace(base, volatility=.117).solve(mu, cov)
    assert np.sqrt(w @ cov @ w) == pytest.approx(.117, abs=1e-6)


def test_profile_penalty():
    assert replace(base, profile="Conservative").solve(mu, cov).A < base.solve(mu, cov).A


def test_horizon():
    assert replace(base, horizon="Over 7 years").solve(mu, cov).A > base.solve(mu, cov).A


@pytest.mark.parametrize("change", [dict(cap=.3), dict(volatility=.05),
                                    dict(preferred=("Z",)), dict(horizon="invalid"),
                                    dict(preferred=("A", "B"), floor=.55),
                                    dict(floor=.7), dict(profile="unknown")])
def test_infeasible(change):
    with pytest.raises(GuidedError):
        replace(base, **change).solve(mu, cov)


def test_exact_capacity():
    np.testing.assert_allclose(replace(base, cap=1/3).solve(mu, cov), 1/3)


def test_rolling_guided():
    p = pd.DataFrame(np.exp(np.random.default_rng(16).normal(0,.01,(200,3)).cumsum(0)),
                     index=pd.bdate_range("2020",periods=200), columns=mu.index)
    mandate = replace(base, preferred=("C",), floor=.2)
    def simulate():
        log = backtest(p, p.A, window=63, months=1, mandate=mandate)[2]
        return log.loc[log.Strategy == "Guided"]
    trades = simulate()
    assert len(trades) > 1 and trades.C.min() >= .1999999
    assert trades[mu.index].max().max() <= .600001
    p.iloc[100:, 0] *= 1.05
    again = simulate()
    pd.testing.assert_frame_equal(trades[trades.Date <= p.index[100]],
                                  again[again.Date <= p.index[100]])
    with pytest.raises(GuidedError, match="2020"):
        backtest(p, p.A, window=63, mandate=replace(base, volatility=.001))
