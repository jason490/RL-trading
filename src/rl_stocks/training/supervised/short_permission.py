"""Causal short permission on the seven-feature open-hold ridge."""

from statistics import mean

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.training.supervised.open_hold import (
    action_from_forecast, annual_models, development_model, forecast, original_episodes)

MIN_SHORT_LABELS = 20


def short_allowed(completed, *, minimum=MIN_SHORT_LABELS):
    return len(completed) >= minimum and mean(completed) < 0


def short_permission_action(value, completed, *, minimum=MIN_SHORT_LABELS):
    if value > 0:
        request = 1.0
    elif value < 0:
        request = -1.0 if short_allowed(completed, minimum=minimum) else 1.0
    else:
        request = 0.0
    return (request, 1.0, 1.0, 1.0)


def _model_for(models, session, *, development=False):
    if development:
        return models
    year = int(session[:4])
    return models[year if year in models else 2018]


def replay_arm(episode, models, *, arm, development=False):
    if arm not in ("control", "candidate"):
        raise ValueError("declared short-permission arm required")
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    rows = []
    switches = 0
    previous = None
    completed = []
    prev_forecast = None
    prev_close = None
    last_year = None
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        year = int(before.session[:4])
        if not development and last_year is not None and year != last_year:
            completed = []
            prev_forecast = None
            prev_close = None
        last_year = year
        if prev_forecast is not None and prev_forecast < 0:
            completed.append(before.close / prev_close - 1)
        model = _model_for(models, before.session, development=development)
        value = forecast(model, episode["features"][i])
        if arm == "control":
            action = action_from_forecast(value)
        else:
            action = short_permission_action(value, completed)
        if previous is not None and action[0] != previous:
            switches += 1
        previous = action[0]
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        prev_forecast = value
        prev_close = before.close
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return dict(symbol=episode["symbol"], rows=rows, events=sim.portfolio.events,
                config=config, switches=switches)


__all__ = [
    "MIN_SHORT_LABELS", "annual_models", "development_model", "forecast",
    "original_episodes", "replay_arm", "short_allowed", "short_permission_action",
]
