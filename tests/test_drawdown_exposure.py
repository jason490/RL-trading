from datetime import date, timedelta

import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.drawdown_exposure import passes
from rl_stocks.evaluation.drawdown_exposure_spec import protocol
from rl_stocks.features.trend.context import trailing_context
from rl_stocks.training.supervised.drawdown_exposure import (
    candidate_action, candidate_exposure, control_action, diagnostic_action,
    drawdown_by_session, fit_direction, fit_risk, forecast, split_continuous_closes)


def bar(day, close=100., split=1.0):
    session = str(date(2017, 1, 1) + timedelta(days=day))
    stamp = session + "T21:00:00+00:00"
    return dict(symbol="ABC", session=session, open_time=session + "T14:00:00+00:00",
                event_time=stamp, available_time=stamp, retrieved_time=stamp,
                provider="yahoo", feed="yahoo", revision="mock",
                open=close, high=close + 1, low=close - 1, close=close, volume=200.,
                split=split, dividend=0.0)


def test_default_simulator_stays_frozen():
    assert SimulationConfig().max_holding == 20
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)


def test_drawdown_is_causal_and_uses_split_continuous_closes():
    bars = [bar(i, close=100. + i) for i in range(260)]
    series = drawdown_by_session(bars)
    assert series[bars[251]["session"]] is None
    assert series[bars[252]["session"]] == pytest.approx(0.0)
    dropped = [bar(i, close=100. + i if i < 259 else 80.) for i in range(260)]
    later = drawdown_by_session(dropped)
    assert later[dropped[259]["session"]] < 0
    prefix = drawdown_by_session(dropped[:259])
    assert prefix[dropped[258]["session"]] == later[dropped[258]["session"]]
    prices = split_continuous_closes(bars)
    assert trailing_context(prices)[252][2] == pytest.approx(0.0)


def test_learned_exposure_stays_inside_the_unlevered_cap():
    assert control_action(0.2) == (1.0, 1.0, 1.0, 1.0)
    assert control_action(-0.2)[0] == -1.0
    risk = dict(scale=0.02)
    assert candidate_exposure(risk, 0.01) == 1.0
    assert candidate_exposure(risk, 0.04) == pytest.approx(0.5)
    action = candidate_action(-0.3, risk, 0.04)
    assert action[0] == pytest.approx(-0.5)
    assert action[1:] == (1.0, 1.0, 1.0)
    overlay = diagnostic_action(0.4, dict(volatility_median=0.01, drawdown_median=-0.05), 0.02, -0.01)
    assert overlay[0] == 0.5


def test_direction_and_risk_ridges_fit_on_declared_rows():
    bars = [bar(i, close=100. + 0.1 * i) for i in range(260)]
    features = [[0.01, 0.02, 0.0, 0.0, 0.5, 0.01, 1.0] for _ in bars]
    episodes = {"ABC-train-0": dict(symbol="ABC", bars=bars, features=features)}
    drawdowns = {"ABC": drawdown_by_session(bars)}
    direction = fit_direction(episodes, last_label=bars[-1]["session"])
    risk = fit_risk(episodes, drawdowns, last_label=bars[-1]["session"])
    assert direction["rows"] == 259
    assert risk["rows"] == 7
    assert risk["scale"] > 0
    value = forecast(direction, features[0])
    assert control_action(value)[1:] == (1.0, 1.0, 1.0)


def test_protocol_and_screen_gates_are_frozen():
    spec = protocol()
    assert spec["schema"] == "drawdown-exposure-v1"
    assert spec["screen_gates"]["maximum_drawdown_gap_pp"] == 2.0
    groups = {
        "stocks": dict(excess=0.0, median_stock_excess=0.0, drawdown=-10.0, holding_drawdown=-10.0),
        "etfs": dict(excess=-1.0, drawdown=-11.0, holding_drawdown=-10.0),
    }
    assert passes(groups, spec["screen_gates"])
    groups["etfs"]["drawdown"] = -12.1
    assert not passes(groups, spec["screen_gates"])
