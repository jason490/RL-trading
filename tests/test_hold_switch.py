from datetime import date, timedelta

import pytest

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.hold_switch import passes, passes_rising_years, year_return
from rl_stocks.evaluation.hold_switch_spec import protocol
from rl_stocks.training.supervised.hold_switch import (
    HURDLE, current_side, hold_switch_action)
from rl_stocks.training.supervised.open_hold import action_from_forecast


def test_default_simulator_stays_frozen():
    assert SimulationConfig().max_holding == 20
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)


def test_hold_switch_keeps_the_current_side_inside_the_cost_hurdle():
    assert HURDLE == 0.0006
    assert current_side([]) == 1.0
    assert current_side([{"exposure": 0.8}]) == 1.0
    assert current_side([{"exposure": -0.4}]) == -1.0
    assert current_side([{"exposure": 0.0}]) == 0.0
    assert hold_switch_action(0.0004, 1.0)[0] == 1.0
    assert hold_switch_action(-0.0004, 1.0)[0] == 1.0
    assert hold_switch_action(-0.002, 1.0)[0] == -1.0
    assert hold_switch_action(0.002, -1.0)[0] == 1.0
    assert hold_switch_action(0.0001, 0.0)[0] == 0.0
    assert action_from_forecast(0.0001)[0] == 1.0
    assert hold_switch_action(0.2, 1.0)[1:] == (1.0, 1.0, 1.0)


def test_year_return_uses_prior_year_equity():
    rows = [
        {"session": "2018-12-31", "equity": 110000.0},
        {"session": "2019-01-02", "equity": 111000.0},
        {"session": "2019-12-31", "equity": 121000.0},
    ]
    assert year_return(rows, 2018) == pytest.approx(10.0)
    assert year_return(rows, 2019) == pytest.approx(10.0)


def test_protocol_and_screen_gates_are_frozen():
    spec = protocol()
    assert spec["schema"] == "hold-switch-v1"
    groups = {
        "stocks": dict(excess=0.0, median_stock_excess=0.0, drawdown=-10.0, holding_drawdown=-10.0),
        "etfs": dict(excess=-1.0, drawdown=-11.0, holding_drawdown=-10.0),
    }
    assert passes(groups, spec["screen_gates"])
    groups["etfs"]["drawdown"] = -12.1
    assert not passes(groups, spec["screen_gates"])
    years = {
        "2018": dict(excess=1.0, rising=False),
        "2019": dict(excess=-1.5, rising=True),
        "2020": dict(excess=-2.0, rising=True),
    }
    assert passes_rising_years(years, spec["screen_gates"])
    years["2019"]["excess"] = -2.1
    assert not passes_rising_years(years, spec["screen_gates"])
