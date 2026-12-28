import numpy as np
import pytest
from test_session_risk import INTERVALS

from rl_stocks.evaluation.session_risk import gate
from rl_stocks.runtime.colab.session_trees import SessionTreesJob
from rl_stocks.training.supervised.session_risk_spec import PAYLOAD
from rl_stocks.training.supervised.session_trees_runner import check_record
from rl_stocks.training.supervised.session_trees_spec import PAYLOAD as TREE_DATA, PROTOCOL, protocol


def test_binding_is_distinct_with_identical_data():
    assert TREE_DATA == PAYLOAD
    assert SessionTreesJob.worker_options == ("--env", "RL_SESSION_TREES="+PROTOCOL)
    assert SessionTreesJob.configuration()["params"]["min_samples_leaf"] == 500
    assert protocol()["seeds"] == [11, 23, 37]


def test_tree_probability_export_and_bounds():
    t = dict(children_left=[1, -1, -1], children_right=[2, -1, -1], threshold=[0., -2., -2.],
             feature=[0, -2, -2], value=[.5, .25, .75])
    x = np.array([[0.], [1.]])
    meta = dict(arm="volatility")
    record = dict(trees=[[t]*16]*2, predictions=[[.25, .25], [.75, .75]], metadata=meta)
    np.testing.assert_allclose(check_record(record, meta, x), record["predictions"])
    with pytest.raises(ValueError):
        check_record(record, meta, np.ones((2, 19)))
    with pytest.raises(ValueError):
        check_record(dict(record, trees=[[t]*15]*2), meta, x)
    with pytest.raises(AssertionError):
        check_record(dict(record, predictions=[[.3]*2]*2), meta, x)
    t["value"][2] = 1.01
    with pytest.raises(ValueError):
        check_record(record, meta, x)


def test_new_study_requires_gain_against_logistic_too():
    base = np.full((5, 2), .2)
    item = dict(prior=base, volatility=base, separated=base*.9, logistic=base*.89)
    paired = dict.fromkeys((11, 23, 37), item)
    refs = ("volatility", "prior", "logistic")
    assert not gate(paired, INTERVALS, references=refs)["passed"]
    item["logistic"] = base
    assert gate(paired, INTERVALS, references=refs)["passed"]
