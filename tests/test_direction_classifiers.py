from dataclasses import replace

import numpy as np
import pytest

from rl_stocks.models.classifiers import directions, estimator, predict
from rl_stocks.training.supervised.direction_data import outcome, split
from rl_stocks.training.supervised.direction_runner import run
from test_core import bar


def test_completed_simulated_target_includes_fees_and_borrow():
    first = bar()
    next_day = bar("2020-01-03")
    assert outcome(first, next_day, 2.) == 0
    assert outcome(first, replace(next_day, close=101.), 2.) == 1
    assert outcome(first, replace(next_day, close=99.), 2.) == -1
    assert outcome(first, replace(next_day, close=100.01), 2.) == 0
    with pytest.raises(ValueError):
        outcome(first, bar("2021-01-01"), 2.)


def test_training_purges_label_at_probe_decision_and_ignores_probe_extremes():
    def row(day, end, value):
        return ["SPY-train-0", day+"T21:15:00Z", end+"T21:15:00Z", [value]*12, 1]
    rows = [row("2017-12-26", "2017-12-27", 1.), row("2017-12-27", "2017-12-28", 3.),
            row("2017-12-28", "2017-12-29", 99.), row("2017-12-29", "2018-01-02", 100.)]
    (x, _), (xp, _), _, norm = split(rows, 2018, "baseline")
    assert x.shape == (2, 7) and xp.shape == (1, 7)
    assert norm["means"] == (2.,)*7
    assert split(rows, 2018, "zarattini")[0][0].shape == (2, 12)
    rows[-1][3][0] = -1e5
    assert split(rows, 2018, "baseline")[-1] == norm
    with pytest.raises(ValueError):
        split(rows, 2024, "baseline")


def test_portable_models_make_decisions_only_from_learned_probabilities():
    x = np.array([[1.]*7, [-1.]*7, [0.]*7])
    w = dict(weights=[[-1.]*7, [0.]*7, [1.]*7], intercept=[0.]*3)
    np.testing.assert_array_equal(directions(predict(w, "logistic", x)), [1, -1, 0])
    tree = dict(left=[1,-1,-1], right=[2,-1,-1], feature=[0,-2,-2], threshold=[0,-2,-2],
                probabilities=[[.5,0,.5],[0,0,1],[1,0,0]])
    weights = {"trees":[tree]*64}
    np.testing.assert_array_equal(directions(predict(weights, "extra_trees", x)), [-1,1,1])
    tree["left"][0] = 0
    with pytest.raises(ValueError, match="topology"):
        predict(weights, "extra_trees", x)
    with pytest.raises(ValueError):
        directions([[.2, .9, .7]])
    with pytest.raises(ValueError):
        estimator("extra_trees", 78)


def test_worker_cannot_fit_locally(tmp_path, monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path)
    assert not list(tmp_path.iterdir())


def test_budget_stop_does_not_consume_new_claim(tmp_path, monkeypatch):
    from test_trpo_smoke_runtime import setup
    from rl_stocks.runtime.colab.budget import BudgetStop

    job, dataset = setup(tmp_path, monkeypatch)
    job.ledger.value["budget_stopped"] = True
    with pytest.raises(BudgetStop, match="before claim"):
        job.run_smoke(dataset)
    assert not job.calls and not (tmp_path / job.spec["claim"]).exists()
