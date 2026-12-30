from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.policy_gates import concentration, gates
from rl_stocks.evaluation.policy_trees import accounts, reference, summarize
from rl_stocks.models.policy_trees import fit_tree, predict, validate_tree
from rl_stocks.runtime.colab.policy_trees import PolicyTreesJob
from rl_stocks.training.supervised import policy_trees_spec as study
from rl_stocks.training.supervised.carry_data import FIELDS
from rl_stocks.training.supervised.policy_trees_data import anchors, cycle, split, validate
from rl_stocks.training.supervised.policy_trees_runner import check_record, route

SPEC = study.protocol()
MENU = study.menu(SPEC)
DATES = ["2018-01-02", "2018-01-03", "2019-02-01", "2020-01-02"]


def bars(n):
    def bar(i):
        day = f"2018-01-{i+1:02d}"
        ts = day+"T21:15:00+00:00"
        return Bar("ABC", day, day+"T14:30:00+00:00", day+"T21:00:00+00:00", ts, ts,
                   "fixture", "daily", "test", 100., 101., 99., 100., 1000.)
    return [bar(i) for i in range(n)]


def test_locked_study_has_independent_protection_choices_and_reference():
    assert len(set(MENU)) == 17 and MENU[0] == (0.,)*4
    assert {x[1:] for x in MENU if x[0] == 1} == {x[1:] for x in MENU if x[0] == -1}
    assert PolicyTreesJob.configuration() == SPEC
    assert reference(SPEC)[0]["seeds"] == [11, 23, 37]
    with pytest.raises(ValueError):
        validate(dict(actions=MENU))
    with pytest.raises(RuntimeError, match="Colab"):
        fit_tree(None, None, None, None, None)


def test_early_stop_and_rejected_gap_both_wait_until_next_block():
    for price in (100., 90.):
        series = bars(21)
        series[1] = replace(series[1], open=price, low=89.)
        sim = Simulator()
        trace = []
        immediate = cycle(Simulator(), series, [1.]*21, 0, 20, MENU[-1])
        final = cycle(sim, series, [1.]*21, 0, 20, MENU[-1], trace=trace)
        assert len(trace) == 20 and final == immediate == trace[0]["equity"]
        assert all(row["raw_action"] == MENU[0] for row in trace[1:])
        assert (trace[0]["rejected"] is not None) == (price == 90.)
        assert final <= 100000 and not sim.portfolio.quantity


def test_holding_exit_and_partial_block_mark():
    sim = Simulator()
    trace = []
    equity = cycle(sim, bars(23), [1.]*23, 0, 20, MENU[-1], trace=trace)
    assert sim.portfolio.events[-1]["reason"] == "holding_limit" and equity < 100000
    assert trace[-1]["quantity"] == 0
    assert cycle(sim, bars(23), [1.]*23, 20, 2, MENU[8], trace=trace) < equity
    assert trace[-1]["quantity"] < 0 and len(trace) == 22
    with pytest.raises(ValueError):
        cycle(sim, bars(23), [1.]*23, 0, 20, MENU[0])


def test_risk_and_costs_reported_for_both_accounts():
    series = bars(23)
    episode = dict(symbol="ABC", bars=[asdict(b) for b in series], atr=[1.]*23)
    actions = {("key", series[i].available_time, series[i+1].available_time): MENU[-1]
               for i in (0, 20)}
    run = accounts(episode, "key", actions, Simulator().config)
    report = summarize({"key": run})
    assert report["risk"]["costs"] > report["holding_risk"]["costs"] > 0
    assert report["risk"]["turnover"] > report["holding_risk"]["turnover"]
    for name in ("risk", "holding_risk"):
        assert report[name]["annualization_sessions"] == 252
        assert report[name]["risk_free_rate"] == 0. and report[name]["volatility"] > 0.


def test_purge_equal_release_and_preserve_censored_terminal_inputs():
    def row(day, release, value):
        return ["ABC", day+"T14:00:00+00:00", day+"T21:15:00+00:00", release,
                [value]*len(FIELDS), None if not release else [0., 1.]]
    rows = [row("2017-08-01", "2017-09-01T21:15:00+00:00", 1.),
            row("2017-09-01", "2018-01-02T14:00:00+00:00", 100.),
            row("2018-01-02", "2018-02-01T21:15:00+00:00", 200.),
            row("2018-02-02", None, 300.)]
    (x, y), (xp, yp), _, norm = split(rows, 2018, 2)
    assert len(x) == len(y) == len(yp) == 1 and len(xp) == 2
    assert set(norm["means"]) == {1.}
    assert list(anchors(rows, "2018-01-02", 2)) == [0, 2]
    with pytest.raises(ValueError):
        split(rows[:-2]+rows[-2:][::-1], 2018, 2)
    with pytest.raises(ValueError):
        anchors(rows, "2019-01-01", 2)


def tree():
    return dict(count=100, scores=[0., .05, .05]+[0.]*14, column=0, threshold=0.,
                left=dict(count=50, scores=[0., .1]+[0.]*15),
                right=dict(count=50, scores=[0., 0., .1]+[0.]*14))


def test_portable_prediction_parity_order_and_root_tie():
    data = np.zeros((2, len(FIELDS)))
    data[1, 0] = .01
    model = tree()
    meta = dict(training_rows=100, actions=MENU, probe_rows=2)
    record = dict(metadata=meta, trees=[model]*16, predictions=[route(model, x) for x in data])
    scores = check_record(record, meta, data)
    assert scores.argmax(axis=1).tolist() == [1, 2]
    roots = predict([model], data, len(FIELDS), roots=True)
    assert roots.argmax(axis=1).tolist() == [1, 1]
    with pytest.raises(ValueError):
        check_record(record, dict(meta, actions=MENU[::-1]), data)
    with pytest.raises(AssertionError):
        check_record(dict(record, predictions=roots), meta, data)
    with pytest.raises(ValueError):
        check_record(dict(record, trees=[model]*15), meta, data)


@pytest.mark.parametrize("field,value", [("threshold", float("inf")), ("column", 19),
                                         ("count", 101), ("scores", [0.]*17)])
def test_malformed_tree_rejected(field, value):
    model = tree()
    model[field] = value
    with pytest.raises(ValueError):
        validate_tree(model, width=19, arms=17, count=100, params=SPEC["params"])


def test_deleting_best_month_preserves_the_rest_of_the_actual_path():
    c = concentration(DATES, [.03, .04, -.02, .05])
    assert c["strongest_day"] == "2020-01-02" and c["strongest_month"] == "2018-01"
    assert c["without_day"] == pytest.approx(.05) and c["without_month"] == pytest.approx(.03)
    with pytest.raises(ValueError):
        concentration(DATES[::-1], [1.]*4)


def test_joint_gate_needs_same_seeds_and_all_groups():
    names = ("original", "transfer", "etfs")
    annual = {str(y): [.1, .08] for y in SPEC["years"]}
    summary = dict(symbols={"ABC": [.20, .12, -.20, -.20, .01]},
                   history=dict(annual_mean_returns=annual))
    paths = dict(policy=[.05]*4, holding=[.03]*4, roots=[.02]*4, long=[.01]*4)
    daily = {s: {g: deepcopy(paths) for g in names} for s in SPEC["seeds"]}
    results = {s: {g: dict(policy=deepcopy(summary)) for g in names} for s in SPEC["seeds"]}
    results[11]["etfs"]["policy"]["symbols"]["ABC"][2] = -.24
    assert gates(DATES, results, daily, SPEC)["passed"]
    daily[23]["transfer"]["roots"] = [.05]*4
    decision = gates(DATES, results, daily, SPEC)
    assert decision["seed_mean"]["passed"] and decision["passing_seeds"] == 1 and not decision["passed"]
    daily[37]["original"]["policy"][0] = .02
    with pytest.raises(ValueError):
        gates(DATES, results, daily, SPEC)
