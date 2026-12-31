from datetime import date, timedelta

import pytest

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.spy_context import passes
from rl_stocks.evaluation.spy_context_spec import protocol
from rl_stocks.training.supervised.spy_context import (
    action_from_forecast, context_by_session, fit_ridge, forecast)


def bar(day, close=100., symbol="ABC"):
    session = str(date(2017, 1, 1) + timedelta(days=day))
    stamp = session + "T21:00:00+00:00"
    return dict(symbol=symbol, session=session, open_time=session + "T14:00:00+00:00",
                event_time=stamp, available_time=stamp, retrieved_time=stamp,
                provider="yahoo", feed="yahoo", revision="mock",
                open=close, high=close + 1, low=close - 1, close=close, volume=200.,
                split=1.0, dividend=0.0)


def test_default_simulator_stays_frozen():
    assert SimulationConfig().max_holding == 20
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)


def test_spy_context_is_causal_and_session_aligned():
    own = [bar(i, close=100. + i) for i in range(25)]
    spy = [bar(i, close=200. + i, symbol="SPY") for i in range(25)]
    series = context_by_session(own, spy)
    assert series[own[19]["session"]] is None
    values = series[own[20]["session"]]
    assert values is not None and len(values) == 3
    prefix = context_by_session(own[:24], spy[:24])
    assert prefix[own[23]["session"]] == series[own[23]["session"]]
    with pytest.raises(ValueError, match="aligned"):
        context_by_session(own, spy[:-1] + [bar(30, symbol="SPY")])


def test_control_and_candidate_ridges_fit_declared_rows():
    bars = [bar(i, close=100. + 0.1 * i) for i in range(25)]
    spy = [bar(i, close=200. + 0.1 * i, symbol="SPY") for i in range(25)]
    features = [[0.01, 0.02, 0.0, 0.0, 0.5, 0.01, 1.0] for _ in bars]
    episodes = {"ABC-train-0": dict(symbol="ABC", bars=bars, features=features)}
    contexts = {"ABC": context_by_session(bars, spy)}
    control = fit_ridge(episodes, last_label=bars[-1]["session"])
    candidate = fit_ridge(episodes, contexts, last_label=bars[-1]["session"])
    assert control["rows"] == 24
    assert candidate["rows"] == 4
    assert action_from_forecast(forecast(control, features[0]))[1:] == (1.0, 1.0, 1.0)
    assert action_from_forecast(0.2)[0] == 1.0
    assert action_from_forecast(-0.2)[0] == -1.0


def test_protocol_and_screen_gates_are_frozen():
    spec = protocol()
    assert spec["schema"] == "spy-context-v1"
    groups = {
        "stocks": dict(excess=0.0, median_stock_excess=0.0, drawdown=-10.0, holding_drawdown=-10.0),
        "etfs": dict(excess=-1.0, drawdown=-11.0, holding_drawdown=-10.0),
    }
    assert passes(groups, spec["screen_gates"])
    groups["etfs"]["drawdown"] = -12.1
    assert not passes(groups, spec["screen_gates"])
