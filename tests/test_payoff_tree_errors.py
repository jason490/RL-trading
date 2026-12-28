import numpy as np
import pytest

from rl_stocks.evaluation.payoff_tree_errors import decompose, panel


def test_constant_market_prediction_and_opposite_stock_order():
    y = np.array([[2., 4.], [3., 1.]])
    p = np.array([[4., 2.], [1., 3.]])
    r = decompose(y, 1., p)
    assert r["common"]["model_sse"] == 0.
    assert r["within"]["model_sse"] == 16.
    assert r["within"]["alignment"] == -8.
    for v in r.values():
        assert v["history_sse"]+v["movement"]-v["alignment"] == v["model_sse"]
    with pytest.raises(ValueError):
        decompose(y, 1., p.T[:1])


def test_realign_by_member_and_require_common_exit():
    rows = [(k, "t", "2020-03-02", "2020-03-03") for k in ["B", "A"]]
    members = {"A", "B"}
    assert panel(rows, members)[1].tolist() == [[1, 0]]
    for error in (rows[:1], rows*2, [rows[0], ("A", "t", "2020-03-02", "2020-03-04")]):
        with pytest.raises(ValueError):
            panel(error, members)
