import numpy as np
import pandas as pd
import pytest

from src.analytics.risk import risk_report


def calculate(values, confidence=95, target=0):
    frame = pd.DataFrame({"P": values})
    report, path = risk_report(frame, confidence, target)
    return report.loc["P"], path.P


def test_exact_tail():
    r, _ = calculate(-np.arange(100) / 1000)
    assert r["Historical VaR"] == pytest.approx(0.095)
    assert r["Historical CVaR"] == pytest.approx(0.097)


def test_fractional_tail():
    r, _ = calculate([-0.12, -0.03] + [0] * 28)
    assert r["Historical CVaR"] == pytest.approx(0.09)


def test_short_tail():
    r, _ = calculate([-0.04, -0.01] + [0] * 28, 99)
    assert r["Historical VaR"] == r["Historical CVaR"] == 0.04


def test_normal_loss():
    r, _ = calculate([-0.01, 0, 0.01])
    assert r["Normal VaR"] == pytest.approx(0.01644854)
    assert r["Normal CVaR"] == pytest.approx(0.02062713)


def test_initial_peak():
    r, path = calculate([-0.1, -0.2, 0.5])
    np.testing.assert_allclose(path, [-0.1, -0.28, 0])
    assert r["Max drawdown"] == pytest.approx(0.28)


def test_calmar():
    r, _ = calculate([0.2, -0.1] + [0] * 250)
    assert r.Calmar == pytest.approx(0.8)


def test_sortino_target():
    r, _ = calculate([0.01, -0.01], target=0.0252)
    downside = 0.0101 * np.sqrt(126)
    assert r["Downside deviation"] == pytest.approx(downside)
    assert r.Sortino == pytest.approx(-0.0252 / downside)


def test_no_loss():
    r, _ = calculate([0.01] * 40)
    assert np.isnan(r.Calmar) and np.isnan(r.Sortino)
    assert r["Historical VaR"] == -0.01


def test_total_loss():
    r, path = calculate([-1, 0.1])
    assert r.Calmar == -1
    assert path.tolist() == [-1, -1]


def test_distinct_strategies():
    frame = pd.DataFrame({"Z": [-0.1, 0], "A": [0, -0.2]})
    r, _ = risk_report(frame)
    assert r.loc["Z", "Historical VaR"] == 0.1
    assert r.loc["A", "Historical VaR"] == 0.2


@pytest.mark.parametrize("values", [[0], [0, np.nan], [0, -1.01], [0, np.inf]])
def test_invalid_returns(values):
    with pytest.raises(ValueError):
        calculate(values)


def test_invalid_confidence():
    with pytest.raises(ValueError):
        calculate([0, 0.1], 90)
