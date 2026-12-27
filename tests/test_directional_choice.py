import numpy as np
import pytest

from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.directional_choice import directional, gate, paired


def test_paired_hurdle_preserves_sign_and_excludes_cash():
    p = np.zeros((16, 5, 2))
    p[:, :, 1] = [.001, -.001, 0, .0005, -.001]
    p[::2, 4, 1] = .003
    p[1::2, 4, 1] = -.001
    p[:, 2] = -.1
    np.testing.assert_array_equal(directional(p), [[1]*3, [-1]*3, [-1, 1, 1], [-1, 1, 1], [-1, 1, 1]])
    with pytest.raises(ValueError):
        directional(p[:15])
    p[0, 1] = np.nan
    with pytest.raises(ValueError):
        directional(p)


def test_prior_persists_across_years_without_future_dependency():
    p = np.zeros((16, 3, 2))
    p[:, 0, 0] = .01
    p[:, 2, 1] = .01
    times = ["2018-12-28", "2018-12-31", "2019-01-02", "2019-01-03"]
    episodes = {"k": dict(bars=[dict(available_time=t) for t in times])}
    table = {("k", times[i], times[i+1]): row for i, row in enumerate(directional(p).tolist())}
    assert list(requests(episodes, table).values()) == [-1, -1, 1]
    np.testing.assert_array_equal(directional(p[:, :2]), directional(p)[:2])


def test_paired_gain_requires_reconciliation():
    assert paired([3, -1], ["a", "b"], .02)["excluding_best_pp"] == -1
    for dates in (["a", "a"], ["b", "a"], ["a", "b"]):
        with pytest.raises(ValueError):
            paired([3, -1], dates, .03)


def test_both_controls_and_overnight_and_seed_checks():
    cell = dict(score=.10, groups=dict(stock=dict(excess_return=0., median_excess_return=0.),
                                      etf=dict(excess_return=0.)), holding_drawdown=-.3,
                mean_max_drawdown=-.31, attribution=dict(overnight=-1.))
    control = dict(score=.08, attribution=dict(overnight=-2.))
    long = dict(score=.07)
    days = np.array([[1., 1.], [1., 2.]])
    pairs = dict.fromkeys([11, 23, 37], (cell, control, days))
    dates = ["a", "b"]
    assert gate(pairs, long, dates)["passed"]
    for i in range(2):
        extreme = days.copy()
        extreme[i] = [days[i].sum()+1, -1]
        failed = {s: (cell, control, extreme) for s in pairs}
        assert not gate(failed, long, dates)["passed"]
    pairs[11] = pairs[23] = (dict(cell, mean_max_drawdown=-.321), control, days)
    result = gate(pairs, long, dates)
    assert result["seed_mean"]["passed"] and not result["passed"]
    cell["attribution"]["overnight"] = -2.
    assert not gate(pairs, long, dates)["seed_mean"]["passed"]
    with pytest.raises(ValueError):
        gate({11: pairs[11]}, long, dates)
