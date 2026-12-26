from dataclasses import asdict, replace

import numpy as np
import pytest
from test_core import bar

from rl_stocks.evaluation.inventory_replay import decisions, gate


def test_actual_inventory_after_stop_and_no_lookahead_on_current_gap():
    bars = [bar(), bar("2020-01-03"), bar("2020-01-06", op=50, high=51, low=49, close=50),
            bar("2020-01-07", op=50, high=51, low=49, close=50)]
    table = {("one", a.available_time, b.available_time): [-1, 0, 1] for a, b in zip(bars, bars[1:])}

    def path():
        return decisions({"one": dict(atr=[2.]*4, bars=list(map(asdict, bars)))}, table)

    assert list(path().values()) == [[1]*3, [1]*3, [0]*3]
    bars[2] = replace(bars[2], open=100, high=101, low=99, close=100)
    assert list(path().values()) == [[1]*3]*3
    table[("extra", 0, 0)] = [1]*3
    with pytest.raises(ValueError):
        path()


def test_inventory_requires_lower_cost_and_positive_gain_without_best_date():
    def pair():
        candidate = dict(score=.56, mean_costs=1000, holding_drawdown=-.3, mean_max_drawdown=-.3,
                         groups=dict(stock=dict(excess_return=0, median_excess_return=0),
                                     etf=dict(excess_return=0)))
        return candidate, dict(score=.50, mean_costs=1500), np.ones((3, 6))

    pairs = {s: pair() for s in (11, 23, 37)}

    def check():
        return gate(pairs, dict(score=.51), ["A", "B", "C"], [str(i) for i in range(6)])

    assert check()["passed"]
    pairs[11][0]["mean_costs"] = 1500
    assert check()["passing_seeds"] == 2
    pairs[23][2][:] = [6, 0, 0, 0, 0, 0]
    assert not check()["passed"]
    del pairs[11]
    with pytest.raises(ValueError):
        check()
