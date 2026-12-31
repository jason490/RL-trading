"""Learned drawdown-aware exposure on the seven-feature open-hold ridge."""

from statistics import median

import numpy as np

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.features.trend.context import trailing_context

FEATURES = ("return_1", "volatility_20", "ema_20_ratio", "ema_50_ratio",
            "rsi_14", "atr_14_ratio", "relative_volume_20")
RISK_FEATURES = ("volatility_20", "atr_14_ratio", "price_drawdown_252")
ALPHA = 1.0
RISK_FLOOR = 1e-8
VOL_INDEX = 1
ATR_INDEX = 5


def original_episodes(data, split):
    expected = set(data["manifest"]["evaluation_symbols"])
    return {key: episode for key, episode in data["episodes"].items()
            if episode["split"] == split and episode["symbol"] in expected}


def history_bars(data, symbol):
    train = data["episodes"][f"{symbol}-train-0"]["bars"]
    validation = data["episodes"][f"{symbol}-validation-0"]["bars"]
    bars = train + validation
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


def drawdown_by_session(bars):
    context = trailing_context(split_continuous_closes(bars))
    return {bar["session"]: None if row is None else row[2]
            for bar, row in zip(bars, context)}


def symbol_drawdowns(data):
    expected = data["manifest"]["evaluation_symbols"]
    return {symbol: drawdown_by_session(history_bars(data, symbol)) for symbol in expected}


def _fit_ridge(xs, ys, *, before, last_label):
    if not xs:
        raise ValueError("drawdown-exposure ridge rows required")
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


def _iter_rows(episodes, drawdowns, *, before=None, last_label="2020-12-02", require_drawdown=False):
    for episode in episodes.values():
        bars = episode["bars"]
        series = drawdowns[episode["symbol"]]
        for i, bar in enumerate(bars[:-1]):
            nxt = bars[i + 1]
            if before is not None and bar["session"] >= before:
                break
            if nxt["session"] > last_label:
                break
            drawdown = series.get(bar["session"])
            if require_drawdown and drawdown is None:
                continue
            yield episode, i, bar, nxt, drawdown


def fit_direction(episodes, *, before=None, last_label="2020-12-02"):
    xs, ys = [], []
    dummy = {episode["symbol"]: {} for episode in episodes.values()}
    for episode, i, bar, nxt, _ in _iter_rows(episodes, dummy, before=before, last_label=last_label):
        xs.append(episode["features"][i])
        ys.append(nxt["close"] / bar["close"] - 1.)
    return _fit_ridge(xs, ys, before=before, last_label=last_label)


def fit_risk(episodes, drawdowns, *, before=None, last_label="2020-12-02"):
    xs, ys, vols, dds = [], [], [], []
    for episode, i, bar, nxt, drawdown in _iter_rows(
            episodes, drawdowns, before=before, last_label=last_label, require_drawdown=True):
        features = episode["features"][i]
        realized = abs(nxt["close"] / bar["close"] - 1.)
        xs.append([features[VOL_INDEX], features[ATR_INDEX], drawdown])
        ys.append(realized)
        vols.append(features[VOL_INDEX])
        dds.append(drawdown)
    model = _fit_ridge(xs, ys, before=before, last_label=last_label)
    scale = float(median(ys))
    if not scale > 0:
        raise ValueError("positive train-only absolute-return median required")
    model.update(scale=scale, volatility_median=float(median(vols)),
                 drawdown_median=float(median(dds)), features=list(RISK_FEATURES))
    return model


def annual_models(train, drawdowns):
    direction, risk = {}, {}
    for year in (2018, 2019, 2020):
        before = f"{year}-01-01"
        direction[year] = fit_direction(train, before=before)
        risk[year] = fit_risk(train, drawdowns, before=before)
    return direction, risk


def development_models(train, drawdowns):
    return (fit_direction(train, last_label="2020-12-02"),
            fit_risk(train, drawdowns, last_label="2020-12-02"))


def control_action(value):
    side = 1.0 if value > 0 else -1.0 if value < 0 else 0.0
    return (side, 1.0, 1.0, 1.0)


def candidate_exposure(risk_model, risk_forecast):
    return min(1.0, risk_model["scale"] / max(risk_forecast, RISK_FLOOR))


def candidate_action(direction, risk_model, risk_forecast):
    side = 1.0 if direction > 0 else -1.0 if direction < 0 else 0.0
    return (side * candidate_exposure(risk_model, risk_forecast), 1.0, 1.0, 1.0)


def diagnostic_action(direction, risk_model, volatility, drawdown):
    side = 1.0 if direction > 0 else -1.0 if direction < 0 else 0.0
    high_risk = (volatility > risk_model["volatility_median"]
                 or drawdown < risk_model["drawdown_median"])
    return (side * (0.5 if high_risk else 1.0), 1.0, 1.0, 1.0)


def _model_for(models, session, *, development=False):
    if development:
        return models
    year = int(session[:4])
    return models[year if year in models else 2018]


def replay_arm(episode, direction_models, risk_models, drawdowns, *, arm, development=False):
    if arm not in ("control", "candidate", "diagnostic"):
        raise ValueError("declared drawdown-exposure arm required")
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    series = drawdowns[episode["symbol"]]
    rows = []
    exposures = []
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        direction_model = _model_for(direction_models, before.session, development=development)
        risk_model = _model_for(risk_models, before.session, development=development)
        features = episode["features"][i]
        direction = forecast(direction_model, features)
        drawdown = series.get(before.session)
        if drawdown is None:
            raise ValueError("completed 252-session drawdown required")
        if arm == "control":
            action = control_action(direction)
        elif arm == "candidate":
            risk_value = forecast(risk_model, [features[VOL_INDEX], features[ATR_INDEX], drawdown])
            action = candidate_action(direction, risk_model, risk_value)
        else:
            action = diagnostic_action(direction, risk_model, features[VOL_INDEX], drawdown)
        exposures.append(abs(action[0]))
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return dict(symbol=episode["symbol"], rows=rows, events=sim.portfolio.events,
                config=config, mean_abs_exposure=float(np.mean(exposures)))
