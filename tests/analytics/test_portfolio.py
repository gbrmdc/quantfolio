import numpy as np
import pandas as pd
import pytest

from src.analytics.portfolio import build_portfolio, equal_weights, moments

R = pd.DataFrame({"A": [0.1, -0.1, 0.05], "B": [-0.1, 0.1, 0.02]})


def test_course_monthly_moments():
    names = ["MSFT", "NORD", "SBUX"]
    mu = pd.Series([0.0427, 0.0015, 0.0285], index=names)
    cov = pd.DataFrame(
        [[0.01, 0.0018, 0.0011], [0.0018, 0.0109, 0.0026], [0.0011, 0.0026, 0.0199]],
        index=names,
        columns=names,
    )
    mean, vol = moments(mu, cov, equal_weights(names))
    assert mean == pytest.approx(0.0727 / 3)
    assert vol**2 == pytest.approx(0.0518 / 9)


def test_daily_rebalancing():
    p = build_portfolio(R, 1000)
    np.testing.assert_allclose(p.wealth, [1000, 1000, 1035])
    assert p.allocation["Target USD"].sum() == pytest.approx(1000)


def test_alignment_and_risk():
    p = build_portfolio(R, 100, {"B": 0.25, "A": 0.75})
    reference = 0.75 * R.A + 0.25 * R.B
    np.testing.assert_allclose(p.daily, reference)
    assert p.annual_mean == pytest.approx(reference.mean() * 252)
    assert p.annual_volatility == pytest.approx(reference.std() * np.sqrt(252))


@pytest.mark.parametrize(
    "weights", [{"A": 0.4, "B": 0.4}, {"A": -0.1, "B": 1.1}, {"A": 1}, {"A": np.nan, "B": 1}]
)
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        build_portfolio(R, 100, weights)


def test_one_asset():
    p = build_portfolio(R[["A"]], 100)
    assert p.wealth.iloc[-1] == pytest.approx(103.95)


def test_zero_capital():
    with pytest.raises(ValueError):
        build_portfolio(R, 0)
