from copy import deepcopy
from dataclasses import asdict

import pytest
from test_core import bar

from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.evaluation.inherited_risk import opening, summarize, windows
from rl_stocks.training.supervised.carry_data import outcome


def test_marks_and_gap_liquidation_leave_actual_state_intact():
    sim = Simulator()
    sim.trade(7, 100, "2018-01-02", "open")
    sim.protection = (97, 104, 110)
    saved = deepcopy(vars(sim))
    split = bar("2018-01-03", 53, 54, 51, 53, split=2, dividend=.5)
    assert opening(sim, split) == sim.portfolio.cash+14*53.5
    assert opening(sim, split, True) < opening(sim, split)-7
    assert vars(sim) == saved


def test_replay_matches_first_flat_payoff_and_preserves_reversal_and_terminal_mark():
    bars = [bar(f"2018-01-0{i}", 99+i, 100+i, 98+i, 99+i) for i in range(1, 6)]
    e = dict(symbol="SPY", split="train", bars=[asdict(b) for b in bars], atr=[2.]*len(bars))
    sides = {("k", b.available_time, c.available_time): side
             for b, c, side in zip(bars[:-1], bars[1:], [1, 1, -1, 1], strict=True)}
    run = account("k", e, sides)
    values = list(windows("k", e, sides, run).values())
    assert [v[1] for v in values] == ["flat", "same", "reverse"]
    assert values[0][3] == pytest.approx(outcome(*bars[:3], 2.)[1])
    assert values[0][2] > values[0][3]
    with pytest.raises(ValueError):
        windows("k", dict(e, split="validation"), sides, run)
    run["rows"][1]["cash"] += 1
    with pytest.raises(ValueError):
        windows("k", e, sides, run)


def test_event_changes_and_forecast_scoring():
    row = summarize([[0, 1, 1, .5, 0, 1], [1, 0, 1, .5, 1, 0]])
    assert row["inventory_flips"] == row["liquidation_flips"] == 1
    assert row["flat_only"] == row["marked_only"] == 1
    assert row["scores"]["separated"]["marked"] == 0
    assert row["scores"]["separated"]["flat"] == 1
    with pytest.raises(ValueError):
        summarize([[0, 1, 1, .5, 1.1, 1]])
