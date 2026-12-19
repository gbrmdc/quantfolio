import numpy as np
import pandas as pd
import pytest

from src.optimization.markowitz import optimize

mu = pd.Series({"A": 0.12, "B": 0.07})
cov = pd.DataFrame(np.diag([0.04, 0.01]), index=mu.index, columns=mu.index)


def test_inverse_variance_for_uncorrelated_assets():
    np.testing.assert_allclose(optimize(mu, cov), [0.2, 0.8], atol=1e-6)


def test_analytic_tangency():
    w = optimize(mu, cov, risk_free=0.02)
    np.testing.assert_allclose(w, [1 / 3, 2 / 3], atol=1e-6)


def test_labels():
    assert optimize(mu, cov.iloc[::-1, ::-1])["A"] == pytest.approx(0.2)


def test_boundary():
    assert optimize(mu, cov, risk_free=0.08)["A"] == pytest.approx(1)


def test_no_positive_excess():
    with pytest.raises(ValueError, match="positive"):
        optimize(mu, cov, risk_free=0.12)


def test_singular():
    w = optimize(mu, cov * 0 + 0.01, risk_free=0)
    assert w.A == pytest.approx(1)


def test_invalid_covariance():
    with pytest.raises(ValueError):
        optimize(mu, -cov)


def test_one_asset():
    assert optimize(mu.iloc[:1], cov.iloc[:1, :1]).A == pytest.approx(1)


def test_realistic_sample():
    r = pd.DataFrame(np.random.default_rng(42).normal(0.0006, 0.01, (252, 8)))
    m, c = r.mean() * 252, r.cov() * 252
    lo = optimize(m, c)
    hi = optimize(m, c, risk_free=0.02)
    eq = np.ones(8) / 8
    for w in [lo, hi]:
        assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert lo @ c @ lo <= eq @ c @ eq + 1e-9

    def sharpe(w):
        return (w @ m - 0.02) / np.sqrt(w @ c @ w)

    assert sharpe(hi) >= sharpe(eq) - 1e-9
