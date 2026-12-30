from datetime import date, timedelta

import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.open_hold import OpenHoldConfig, open_hold_config
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.environment.observations.state import portfolio_state
from rl_stocks.evaluation.open_hold_compare import passes, select_checkpoint
from rl_stocks.evaluation.open_hold_spec import protocol
from rl_stocks.training.supervised.open_hold import (
    action_from_forecast, fit_ridge, forecast, replay_supervised)


def bar(day, close=100.):
    session = str(date(2020, 1, 1) + timedelta(days=day))
    stamp = session + "T21:00:00+00:00"
    return Bar("ABC", session, session + "T14:00:00+00:00", stamp, stamp, stamp,
               "yahoo", "yahoo", "mock", close, close + 1, close - 1, close, 200.)


def test_default_simulator_still_exits_at_twenty_sessions():
    sim = Simulator()
    previous = bar(0)
    for day in range(1, 21):
        current = bar(day)
        row = sim.advance((1., 1., 1., 1.), previous, current, 2.)
        previous = current
    assert row["quantity"] == 0
    assert any(event["reason"] == "holding_limit" for event in sim.portfolio.events)
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)


def test_open_hold_contract_keeps_inventory_past_twenty_sessions():
    config = open_hold_config()
    assert config.holding_limit is False and config.age_scale == 20.
    sim = Simulator(config)
    previous = bar(0)
    for day in range(1, 25):
        current = bar(day)
        row = sim.advance((1., 1., 1., 1.), previous, current, 2.)
        previous = current
    assert row["quantity"] > 0
    assert all(event["reason"] != "holding_limit" for event in sim.portfolio.events)
    state = portfolio_state(sim, 100.)
    assert state[2] == sim.portfolio.age / 20.
    with pytest.raises(ValueError, match="open-hold"):
        OpenHoldConfig(holding_limit=True)


def test_ridge_actions_follow_the_declared_sign_rule():
    episodes = {
        "ABC-train-0": dict(
            bars=[{"session": "2017-01-0" + str(i), "close": 100. + i} for i in range(1, 6)],
            features=[[0.1, 0.2, 1.0, 1.0, 50.0, 0.02, 1.0] for _ in range(5)])
    }
    model = fit_ridge(episodes, last_label="2017-01-05")
    value = forecast(model, episodes["ABC-train-0"]["features"][0])
    assert action_from_forecast(value)[1:] == (1.0, 1.0, 1.0)
    assert action_from_forecast(0.2)[0] == 1.0
    assert action_from_forecast(-0.2)[0] == -1.0
    assert action_from_forecast(0.0)[0] == 0.0
    episode = dict(
        symbol="ABC",
        bars=[dict(symbol=b.symbol, session=b.session, open_time=b.open_time,
                   event_time=b.event_time, available_time=b.available_time,
                   retrieved_time=b.retrieved_time, provider=b.provider, feed=b.feed,
                   revision=b.revision, open=b.open, high=b.high, low=b.low,
                   close=b.close, volume=b.volume)
              for b in (bar(0), bar(1), bar(2))],
        features=[[0.1, 0.2, 1.0, 1.0, 50.0, 0.02, 1.0] for _ in range(3)],
        atr=[2., 2., 2.])
    episode["bars"][0]["session"] = "2017-12-29"
    replay = replay_supervised(episode, {2018: model, 2019: model, 2020: model})
    assert len(replay["rows"]) == 2


def test_protocol_and_screen_gates_are_frozen():
    spec = protocol()
    assert spec["rl"]["checkpoints"] == [16384, 32768, 49152]
    assert select_checkpoint({16384: 10., 32768: 12., 49152: 12.}) == 32768
    gates = spec["screen_gates"]
    good = {group: dict(excess=-1.0, median_stock_excess=-1.0, drawdown=-20.0, holding_drawdown=-20.0)
            for group in ("stocks", "etfs", "all")}
    bad = {group: dict(excess=-3.0, median_stock_excess=-3.0, drawdown=-23.0, holding_drawdown=-20.0)
           for group in ("stocks", "etfs", "all")}
    assert passes(good, gates) and not passes(bad, gates)
