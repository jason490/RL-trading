from datetime import date, timedelta
from pathlib import Path

import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.latest_year_observation import episodes, frozen_models
from rl_stocks.evaluation.latest_year_observation_spec import protocol
from rl_stocks.training.supervised.hold_switch import HURDLE, hold_switch_action


def weekday_bars(end, symbol="SPY"):
    bars = []
    day = date(2024, 1, 2)
    close = 100.0
    while day <= end:
        if day.weekday() < 5:
            session = str(day)
            stamp = session + "T21:00:00+00:00"
            bars.append(Bar(symbol, session, session + "T14:00:00+00:00", stamp, stamp, stamp,
                            "yahoo", "yahoo", "mock", close, close + 1, close - 1, close, 200.))
            close += 0.1
        day += timedelta(days=1)
    return bars


def test_default_simulator_stays_frozen():
    assert SimulationConfig().max_holding == 20
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)


def test_protocol_keeps_the_observation_closed_for_selection():
    spec = protocol()
    assert spec["training_performed"] is False
    assert spec["used_for_selection"] is False
    assert spec["observation"] == ["2026-01-02", "2026-12-30"]
    assert spec["completed_session_update"]["session"] == "2026-12-30"
    assert spec["models"]["hold_switch"]["hurdle"] == HURDLE
    models = frozen_models(spec)
    assert models["ridge"]["last_label"] == "2020-12-02"
    assert models["hold_switch"]["weights"] == models["ridge"]["weights"]
    assert models["context"]["features"][-3:] == [
        "market_return_20", "market_volatility_20", "relative_market_return_20"]
    assert hold_switch_action(0.0004, 1.0)[0] == 1.0


def test_observation_window_requires_complete_2026_features():
    spec = dict(protocol())
    spec["observation"] = ["2026-01-02", "2026-01-06"]
    panel = episodes({"SPY": weekday_bars(date(2026, 1, 6))}, spec)
    episode = panel["SPY-observation-0"]
    assert episode["bars"][0]["session"] == "2026-01-02"
    assert episode["bars"][-1]["session"] == "2026-01-06"
    source = Path("src/rl_stocks/evaluation/latest_year_observation.py").read_text()
    assert "fit_ridge" not in source
    assert "require_colab_cpu" not in source
    parent = Path("src/rl_stocks/evaluation/current_year_observation.py").read_text()
    assert "hold_switch" not in parent
