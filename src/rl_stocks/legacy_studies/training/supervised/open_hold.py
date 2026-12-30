"""Annual seven-feature ridge actions for the open-hold comparison."""

from statistics import mean, pstdev

import numpy as np

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator

FEATURES = ("return_1", "volatility_20", "ema_20_ratio", "ema_50_ratio",
            "rsi_14", "atr_14_ratio", "relative_volume_20")
ALPHA = 1.0


def original_episodes(data, split):
    expected = set(data["manifest"]["evaluation_symbols"])
    return {key: episode for key, episode in data["episodes"].items()
            if episode["split"] == split and episode["symbol"] in expected}


def _rows(episodes, *, before=None, last_label="2020-12-02"):
    xs, ys = [], []
    for episode in episodes.values():
        bars = episode["bars"]
        for i, bar in enumerate(bars[:-1]):
            nxt = bars[i + 1]
            if before is not None and bar["session"] >= before:
                break
            if nxt["session"] > last_label:
                break
            xs.append(episode["features"][i])
            ys.append(nxt["close"] / bar["close"] - 1.)
    if not xs:
        raise ValueError("open-hold ridge rows required")
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def fit_ridge(episodes, *, before=None, last_label="2020-12-02"):
    x, y = _rows(episodes, before=before, last_label=last_label)
    means = x.mean(axis=0)
    scales = np.maximum(x.std(axis=0), 1e-8)
    z = (x - means) / scales
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1]) * ALPHA
    penalty[0, 0] = 0.
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return dict(means=means.tolist(), scales=scales.tolist(), weights=weights.tolist(),
                rows=len(y), before=before, last_label=last_label)


def forecast(model, features):
    z = (np.asarray(features, dtype=float) - model["means"]) / model["scales"]
    return float(model["weights"][0] + z @ np.asarray(model["weights"][1:]))


def action_from_forecast(value):
    side = 1.0 if value > 0 else -1.0 if value < 0 else 0.0
    return (side, 1.0, 1.0, 1.0)


def annual_models(train):
    return {year: fit_ridge(train, before=f"{year}-01-01") for year in (2018, 2019, 2020)}


def development_model(train):
    return fit_ridge(train, last_label="2020-12-02")


def replay_supervised(episode, models, *, development=False):
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    rows = []
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        year = int(before.session[:4])
        model = models if development else models[year if year in models else 2018]
        action = action_from_forecast(forecast(model, episode["features"][i]))
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return dict(symbol=episode["symbol"], rows=rows, events=sim.portfolio.events, config=config)


def feature_moments(rows):
    cols = list(zip(*rows))
    return [mean(c) for c in cols], [max(pstdev(c), 1e-8) for c in cols]
