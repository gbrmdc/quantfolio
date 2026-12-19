import numpy as np
import pandas as pd
import pytest

from src.optimization.frontier import risk_map

mu = pd.Series({"A": 0.12, "B": 0.07})
cov = pd.DataFrame(np.diag([0.04, 0.01]), index=mu.index, columns=mu.index)


def test_two_asset_solution():
    edge, _ = risk_map(mu, cov, points=5)
    np.testing.assert_allclose(edge.A, np.linspace(0.2, 1, 5), atol=1e-7)
    np.testing.assert_allclose(edge["Annual mean"], np.linspace(0.08, 0.12, 5))
    np.testing.assert_allclose(edge["Annual volatility"] ** 2, 0.04 * edge.A**2 + 0.01 * edge.B**2)


def test_equal_means():
    edge, _ = risk_map(mu * 0, cov)
    assert len(edge) == 1
    assert edge.A.iloc[0] == pytest.approx(0.2)


def test_tied_highest_mean():
    m = pd.Series([0.08, 0.12, 0.12])
    edge, _ = risk_map(m, pd.DataFrame(np.eye(3)))
    np.testing.assert_allclose(edge.iloc[-1, 2:], [0, 0.5, 0.5])


def test_reproducibility():
    edge, cloud = risk_map(mu, cov, samples=100)
    other, redraw = risk_map(mu, cov, seed=7, samples=100)
    pd.testing.assert_frame_equal(edge, other)
    pd.testing.assert_frame_equal(cloud, risk_map(mu, cov.iloc[::-1], samples=100)[1])
    assert not cloud.equals(redraw)


def test_feasible_weights():
    for frame in risk_map(mu, cov):
        assert frame[["A", "B"]].min().min() >= 0
        np.testing.assert_allclose(frame.A + frame.B, 1)


def test_identical_risk():
    edge, _ = risk_map(mu, cov * 0 + 0.01)
    assert len(edge) == 1 and edge.A.iloc[0] == 1


@pytest.mark.parametrize("kwargs", [{"points": 1}, {"samples": 0}])
def test_invalid_size(kwargs):
    with pytest.raises(ValueError):
        risk_map(mu, cov, **kwargs)
