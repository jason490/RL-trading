"""Compact SPY context on the seven-feature open-hold ridge."""

import math
from statistics import pstdev

import numpy as np

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator

FEATURES = ("return_1", "volatility_20", "ema_20_ratio", "ema_50_ratio",
            "rsi_14", "atr_14_ratio", "relative_volume_20")
CONTEXT = ("market_return_20", "market_volatility_20", "relative_market_return_20")
ALPHA = 1.0


def original_episodes(data, split):
    expected = set(data["manifest"]["evaluation_symbols"])
    return {key: episode for key, episode in data["episodes"].items()
            if episode["split"] == split and episode["symbol"] in expected}


def history_bars(data, symbol):
    bars = (data["episodes"][f"{symbol}-train-0"]["bars"]
            + data["episodes"][f"{symbol}-validation-0"]["bars"])
    if any(bar["session"] >= "2024-01-01" for bar in bars):
        raise ValueError("retired 2024+ bars stay closed")
    return bars


def split_continuous_closes(bars):
    factor = 1.0
    prices = []
    for bar in bars:
        factor *= bar["split"]
        prices.append(bar["close"] * factor)
    return prices


def context_by_session(symbol_bars, spy_bars):
    if [bar["session"] for bar in symbol_bars] != [bar["session"] for bar in spy_bars]:
        raise ValueError("SPY context requires aligned sessions")
    own = split_continuous_closes(symbol_bars)
    market = split_continuous_closes(spy_bars)
    result = {}
    for i, bar in enumerate(symbol_bars):
        if i < 20:
            result[bar["session"]] = None
            continue
        market_return = math.log(market[i] / market[i - 20])
        own_return = math.log(own[i] / own[i - 20])
        volatility = pstdev([math.log(market[j] / market[j - 1]) for j in range(i - 19, i + 1)])
        result[bar["session"]] = [market_return, volatility, own_return - market_return]
    return result


def symbol_contexts(data):
    spy = history_bars(data, "SPY")
    return {symbol: context_by_session(history_bars(data, symbol), spy)
            for symbol in data["manifest"]["evaluation_symbols"]}


def _fit_ridge(xs, ys, *, before, last_label):
    if not xs:
        raise ValueError("SPY-context ridge rows required")
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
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


def fit_ridge(episodes, contexts=None, *, before=None, last_label="2020-12-02"):
    xs, ys = [], []
    for episode in episodes.values():
        bars = episode["bars"]
        series = None if contexts is None else contexts[episode["symbol"]]
        for i, bar in enumerate(bars[:-1]):
            nxt = bars[i + 1]
            if before is not None and bar["session"] >= before:
                break
            if nxt["session"] > last_label:
                break
            row = list(episode["features"][i])
            if series is not None:
                extra = series.get(bar["session"])
                if extra is None:
                    continue
                row.extend(extra)
            xs.append(row)
            ys.append(nxt["close"] / bar["close"] - 1.)
    model = _fit_ridge(xs, ys, before=before, last_label=last_label)
    model["features"] = list(FEATURES if contexts is None else FEATURES + CONTEXT)
    return model


def annual_models(train, contexts):
    control, candidate = {}, {}
    for year in (2018, 2019, 2020):
        before = f"{year}-01-01"
        control[year] = fit_ridge(train, before=before)
        candidate[year] = fit_ridge(train, contexts, before=before)
    return control, candidate


def development_models(train, contexts):
    return (fit_ridge(train, last_label="2020-12-02"),
            fit_ridge(train, contexts, last_label="2020-12-02"))


def action_from_forecast(value):
    side = 1.0 if value > 0 else -1.0 if value < 0 else 0.0
    return (side, 1.0, 1.0, 1.0)


def _model_for(models, session, *, development=False):
    if development:
        return models
    year = int(session[:4])
    return models[year if year in models else 2018]


def replay_arm(episode, models, contexts, *, arm, development=False):
    if arm not in ("control", "candidate"):
        raise ValueError("declared SPY-context arm required")
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    series = contexts[episode["symbol"]]
    rows = []
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        model = _model_for(models, before.session, development=development)
        features = list(episode["features"][i])
        if arm == "candidate":
            extra = series.get(before.session)
            if extra is None:
                raise ValueError("completed 20-session SPY context required")
            features.extend(extra)
        action = action_from_forecast(forecast(model, features))
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return dict(symbol=episode["symbol"], rows=rows, events=sim.portfolio.events, config=config)
