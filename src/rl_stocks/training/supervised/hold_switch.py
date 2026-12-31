"""Cost-aware hold-or-switch actions on the seven-feature open-hold ridge."""

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.training.supervised.open_hold import (
    action_from_forecast, annual_models, development_model, forecast, original_episodes)

HURDLE = 2 * (1.0 + 2.0) / 10000


def current_side(rows):
    if not rows:
        return 1.0
    exposure = rows[-1]["exposure"]
    if exposure > 0.05:
        return 1.0
    if exposure < -0.05:
        return -1.0
    return 0.0


def hold_switch_action(value, side, *, hurdle=HURDLE):
    if abs(value) <= hurdle:
        request = side
    else:
        request = 1.0 if value > 0 else -1.0 if value < 0 else 0.0
    return (request, 1.0, 1.0, 1.0)


def _model_for(models, session, *, development=False):
    if development:
        return models
    year = int(session[:4])
    return models[year if year in models else 2018]


def replay_arm(episode, models, *, arm, development=False):
    if arm not in ("control", "candidate"):
        raise ValueError("declared hold-switch arm required")
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    rows = []
    switches = 0
    previous = None
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        model = _model_for(models, before.session, development=development)
        value = forecast(model, episode["features"][i])
        if arm == "control":
            action = action_from_forecast(value)
        else:
            action = hold_switch_action(value, current_side(rows))
        if previous is not None and action[0] != previous:
            switches += 1
        previous = action[0]
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return dict(symbol=episode["symbol"], rows=rows, events=sim.portfolio.events,
                config=config, switches=switches)


__all__ = [
    "HURDLE", "annual_models", "current_side", "development_model",
    "forecast", "hold_switch_action", "original_episodes", "replay_arm",
]
