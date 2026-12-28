import numpy as np
import pytest

from rl_stocks.evaluation.payoff_trees import compare, diagnostics, gate
from rl_stocks.runtime.colab.payoff_trees import PayoffTreesJob
from rl_stocks.training.supervised import payoff_trees_spec as study
from rl_stocks.training.supervised.payoff_trees_runner import check_record, spread

DATES = [("2018-01-02", "2018-01-03"), ("2018-01-03", "2018-01-04"),
         ("2019-01-31", "2019-02-01"), ("2019-02-04", "2019-02-05"),
         ("2020-01-02", "2020-01-03")]


def test_deletions_use_both_endpoints_and_count_same_month_once():
    v = compare([0., 0., 0., 0., 0.], [3., 4., 4., 5., 1.], DATES)
    assert v["best_date"] == "2018-01-03" and v["excluding_date_sse_gain"] == 10
    assert v["best_month"] == "2019-02" and v["excluding_month_sse_gain"] == 8
    assert v["passed"]
    v = compare([1.]*5, [1., 1., 5., 5., 1.], DATES)
    assert not v["passed"] and v["excluding_month_sse_gain"] == 0
    with pytest.raises(ValueError):
        compare([1.]*5, [2.]*5, DATES[:-1]+[("2020-12-02", "2020-12-03")])
    with pytest.raises(ValueError):
        compare([1.]*5, [0.]*5, DATES)


def test_both_references_and_mean_and_two_joint_passes_required():
    good = dict(trees=np.ones(5)*.95, ridge=np.ones(5), prior=np.ones(5))
    weak = dict(good, prior=np.ones(5)*.94)
    assert gate({11: good, 23: weak, 37: good}, DATES)["passed"]
    r = gate({11: weak, 23: weak, 37: good}, DATES)
    assert r["seed_mean"]["passed"] and not r["passed"]
    r = gate({11: good, 23: good, 37: dict(good, trees=np.ones(5)*2)}, DATES)
    assert r["passing_seeds"] == 2 and not r["passed"]
    with pytest.raises(ValueError):
        gate({11: good}, DATES)


def test_long_minus_short_and_ties():
    y = spread(np.array([[2., 1., 4., 5.], [1., 3., -1., -2.], [0., 0., 1., 1.]]))
    np.testing.assert_array_equal(y, [-1., 2., 0.])
    r = diagnostics(np.array([-1., 2., -1.]), y)
    assert r["correct"] == 2 and r["shorts"] == 2 and r["correct_shorts"] == 1


def test_portable_ensemble_rejects_changed_forecasts_and_metadata():
    meta = dict(arm="separated", seed=11)
    xp = np.zeros((2, 19))
    tree = dict(children_left=[-1], children_right=[-1], feature=[-2], threshold=[-2.], value=[-.1])
    record = dict(metadata=meta, trees=[tree]*16, predictions=[-.1, -.1])
    np.testing.assert_allclose(check_record(record, meta, xp), [-.1, -.1])
    with pytest.raises(ValueError):
        check_record(record, dict(meta, seed=37), xp)
    with pytest.raises(ValueError):
        check_record(dict(record, trees=[tree]*15), meta, xp)
    with pytest.raises(AssertionError):
        check_record(dict(record, predictions=[0., 0.]), meta, xp)
    assert PayoffTreesJob.worker_options == ("--env", "RL_PAYOFF_TREES="+study.PROTOCOL)
    assert PayoffTreesJob.configuration()["params"]["max_depth"] == 4
