import numpy as np
import pandas as pd
import pytest

from src.analytics.backtest import backtest


def sample(n=310):
    rng = np.random.default_rng(16)
    return pd.DataFrame(
        np.exp(rng.normal(0.001, 0.01, (n, 3)).cumsum(0)),
        columns=["A", "B", "SPY"],
        index=pd.bdate_range("2022-01-03", periods=n),
    )


def run(p, **kwargs):
    return backtest(p[["A", "B"]], p.SPY, **kwargs)


def test_no_future_information():
    p = sample()
    _, path, log = run(p, window=63, months=1)
    altered = p.copy()
    altered.iloc[180:, 0] *= 2
    _, changed, new_log = run(altered, window=63, months=1)
    pd.testing.assert_frame_equal(path.loc[: p.index[179]], changed.loc[: p.index[179]])
    pd.testing.assert_frame_equal(
        log[log.Date <= p.index[180]], new_log[new_log.Date <= p.index[180]]
    )
    assert not path.equals(changed)


def test_execution_close_excluded():
    p = sample()
    log = run(p)[2]
    p.iloc[127, 0] *= 3
    pd.testing.assert_frame_equal(log.head(4), run(p)[2].head(4))
    assert (log["Training end"] < log.Date).all()


@pytest.mark.parametrize("months", [1, 3, 6])
def test_calendar(months):
    p = sample()
    _, path, log = run(p, months=months)
    dates = path.index[:-1]
    groups = dates.year * 12 + (dates.month - 1) // months
    assert list(log.loc[log.Strategy == "Equal weight", "Date"]) == list(
        dates[~groups.duplicated()]
    )


def test_entry_cost_and_benchmark():
    p = sample()
    s, path, log = run(p, bps=25)
    label = "Benchmark (SPY)"
    assert len(log[log.Strategy == label]) == 1
    assert s.loc[label, "Costs USD"] == 25
    assert s.loc[label, "Turnover ex entry"] == 0
    np.testing.assert_allclose(path[label].iloc[1:], 9975 * p.SPY.iloc[128:] / p.SPY.iloc[127])


def test_drift_and_turnover():
    p = sample(10) * 0 + 1
    p.index = pd.bdate_range("2024-01-23", periods=10)
    p.iloc[4:, 0] = 2
    _, path, log = run(p, window=2, months=1, bps=100)
    eq = log[log.Strategy == "Equal weight"]
    assert eq.iloc[1].Turnover == pytest.approx(1 / 6)
    assert eq.iloc[1]["Cost USD"] == pytest.approx(14850 / 600)
    assert path["Equal weight"].iloc[-1] == pytest.approx(14850 * (1 - 1 / 600))


def test_custom_order():
    p = sample()
    _, path, _ = run(p, custom={"B": 1, "A": 0}, bps=0)
    np.testing.assert_allclose(path.Custom, 10000 * p.B.iloc[127:] / p.B.iloc[127])


def test_missing_closes():
    p = sample()
    p.iloc[140, 2] = np.nan
    path = run(p)[1]
    assert p.index[140] not in path.index
    assert path.iloc[-1, -1] == pytest.approx(9990 * p.SPY.iloc[-1] / p.SPY.iloc[127])


def test_unavailable_optimizer():
    _, path, log = run(sample() * 0 + 1)
    rows = log[log.Strategy == "Maximum Sharpe"]
    assert rows.Action.iloc[0] == "Equal fallback"
    assert (rows.Action.iloc[1:] == "Hold").all()
    assert (rows.Reason != "").all()
    np.testing.assert_allclose(path.iloc[-1], 9990)


def test_fees_reduce_ending_value():
    p = sample()
    assert (run(p, bps=0)[1].iloc[-1] > run(p, bps=20)[1].iloc[-1]).all()


@pytest.mark.parametrize(
    "args",
    [{"window": 500}, {"bps": -1}, {"months": 4}, {"capital": 0}, {"custom": {"A": 0.2, "B": 0.7}}],
)
def test_invalid(args):
    with pytest.raises(ValueError):
        run(sample(), **args)
