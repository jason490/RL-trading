from copy import deepcopy
from datetime import date, timedelta

import numpy as np
import pytest

from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.models.payoffs import directions, position_means, predict, restore
from rl_stocks.training.supervised.payoff_data import advance, features, split, targets, validate
from rl_stocks.training.supervised.payoff_runner import check_record, run
from rl_stocks.training.supervised.payoff_spec import protocol
from test_core import bar


def test_payoff_labels_include_switching_costs_and_preserve_start_state():
    bars = [bar(str(date(2020, 1, 2) + timedelta(days=i))) for i in range(11)]
    atr = [2.] * len(bars)
    sim = Simulator()
    short, long = targets(sim, bars, atr, 0)
    assert short < long < 0
    advance(sim, bars, atr, 0, 1)
    initial = deepcopy(vars(sim))
    x = features(sim, 100., [0] * 7)
    assert x[7] == 1 and x[9] == 5
    reverse, hold = targets(sim, bars, atr, 5)
    assert reverse < 0 < hold
    assert initial == vars(sim)
    assert hold == pytest.approx(.0003, abs=1e-6)
    with pytest.raises(ValueError, match="complete"):
        targets(sim, bars, atr, 6)
    with pytest.raises(ValueError, match="training-only"):
        targets(sim, bars[:-1] + [bar("2021-01-02")], atr, 5)


def test_fold_purges_equal_timestamp_and_overlapping_outcome():
    def row(start, day, end, v):
        return ["SPY", start + "T21:00:00Z", day, end + "T21:00:00Z", 0,
                [v] * 7 + [0] * 7, [v, -v]]
    rows = [row("2017-11-01", "2017-11-02", "2017-11-08", 1),
            row("2017-12-21", "2017-12-22", "2017-12-29", 7),
            row("2017-12-22", "2017-12-26", "2018-01-02", 12),
            row("2017-12-29", "2018-01-02", "2018-01-08", 999)]
    fit, probe, _, norm = split(rows, 2018)
    assert len(fit[0]) == len(probe[0]) == 1 and norm["means"][0] == 1
    with pytest.raises(ValueError):
        split(rows, 2021)
    with pytest.raises(ValueError):
        validate({"rows": rows})


def test_frozen_multioutput_forest_schema_directions_and_parity():
    tree = dict(children_left=[1, -1, -1], children_right=[2, -1, -1], feature=[13, -2, -2],
                threshold=[0, -2, -2], value=[[0, 0], [.1, -.1], [-.1, .1]])
    weights = [tree] * 64
    x = np.array([[1.] * 14, [-1.] * 14])
    p = predict(restore(weights), x)
    assert directions(p).tolist() == [1, -1]
    assert directions([[1, 1], [-1, -2], [0, 0]]).tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        predict(restore(weights), x[:, :-1])
    with pytest.raises(ValueError):
        directions([[np.nan, 2.]])
    record = dict(weights=weights, predictions=p.tolist(), metadata={"seed": 11})
    check_record(record, {"seed": 11}, x)
    with pytest.raises(ValueError):
        check_record(record, {"seed": 23}, x)
    tree["children_left"][0] = 0
    with pytest.raises(ValueError):
        restore(weights)


def test_control_uses_only_training_inventory_groups():
    y = np.array([[1., 0.], [0., 2.], [3., 0.], [0., 4.]])
    assert position_means(y, np.array([-1, 1, 0, 1])).tolist() == [[1, 0], [3, 0], [0, 3]]
    assert protocol()["seeds"] == [11, 23, 37]


def test_fitting_requires_remote_cpu(tmp_path):
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path)
    assert not list(tmp_path.iterdir())


def test_gate_requires_two_seeds_and_mean_without_using_decliners():
    from rl_stocks.evaluation.position_payoffs import gate

    cell = dict(score=.5, holding_drawdown=-.25, mean_max_drawdown=-.25,
                groups={"stock": {"excess_return": 0., "median_excess_return": 0.},
                        "etf": {"excess_return": 0.}},
                yearly={str(y): dict(sse=90., control_sse=100.) for y in (2018, 2019, 2020)})
    results = {str(s): deepcopy(cell) for s in (11, 23, 37)}
    control = {"score": .25}
    assert gate(results, control)["passed"]
    results["11"]["score"] = .2
    assert gate(results, control)["passed"]
    results["11"]["groups"]["etf"]["excess_return"] = -.1
    check = gate(results, control)
    assert check["passing_seeds"] == 2 and not check["passed"]
    results["11"]["groups"]["etf"]["excess_return"] = 0.
    for year in ("2018", "2019"):
        results["23"]["yearly"][year]["sse"] = 101.
    check = gate(results, control)
    assert check["seed_mean"]["passed"] and not check["passed"]
    with pytest.raises(ValueError):
        gate({"11": cell}, control)


def test_diagnostic_branches_do_not_mutate_account_or_protection():
    from rl_stocks.evaluation.position_payoffs import realized_advantage

    bars = [bar(str(date(2020, 1, 2) + timedelta(days=i))) for i in range(11)]
    atr = [2.] * len(bars)
    sim = Simulator()
    advance(sim, bars, atr, 0, -1)
    before = deepcopy(vars(sim))
    assert realized_advantage(sim, bars, atr, 5, 0) == 0.
    assert realized_advantage(sim, bars, atr, 5, 1) == targets(sim, bars, atr, 5)[1]
    assert vars(sim) == before


def test_payoff_error_components_separate_histories_and_require_matched_symbols():
    from rl_stocks.evaluation.payoff_errors import components

    keys = [(s, "decision", "open", "end", h) for h in (-1, 1) for s in ("A", "B")]
    errors = np.array([[2., 2.], [2., 2.], [-1., 1.], [1., -1.]])
    assert components(keys, errors, 2) == dict(common=16., within=4., total=20.)
    with pytest.raises(ValueError, match="complete"):
        components(keys[:-1], errors[:-1], 2)
    with pytest.raises(ValueError, match="complete"):
        components(keys[:-1] + [keys[-2]], errors, 2)
