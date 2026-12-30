"""Score frozen, out-of-fold direction probabilities and replay continuous accounts."""

from collections import Counter
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, digest
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.models.classifiers import directions, predict
from rl_stocks.reporting.initialization import group_metrics
from rl_stocks.training.supervised.direction_data import protocol
from rl_stocks.training.supervised.direction_runner import folds, validate

HOLDING = "4e4e4bcd110710107c265599df56c970461fb62b6b3427db09418b3e1f74ebe9"


def scores(y, target, probabilities):
    prior = np.bincount(y + 1, minlength=3) / len(y)
    truth = np.eye(3)[target + 1]
    return dict(rows=len(target), brier=float(np.square(probabilities - truth).sum(axis=1).mean()),
                prior_brier=float(np.square(prior - truth).sum(axis=1).mean()),
                accuracy=float(np.mean(directions(probabilities) == target)),
                prior_accuracy=float(np.mean(directions(prior[None, :])[0] == target)),
                label_counts=np.bincount(target + 1, minlength=3).tolist())


def return_history(runs):
    """Equal initial dollars per account, carrying positions across fold boundaries."""
    series = {}
    for run in runs.values():
        path = {}
        for model, hold in zip(run["rows"], run["baselines"]["buy_hold"]["rows"], strict=True):
            if model["session"] != hold["session"]:
                raise ValueError("unmatched holding date")
            path[model["session"][:7]] = (model["equity"], hold["equity"])
        if series and path.keys() != next(iter(series.values())).keys():
            raise ValueError("unmatched account months")
        series[run["symbol"]] = path
    monthly, annual = {}, {}
    start = np.full((len(series), 2), 100000.)
    previous = start
    for month in next(iter(series.values())):
        equity = np.array([s[month] for s in series.values()])
        year = month[:4]
        if year not in annual:
            opening = previous
        monthly[month] = (equity / start - 1).mean(axis=0).tolist()
        annual[year] = (equity / opening - 1).mean(axis=0).tolist()
        previous = equity
    return dict(columns=["classifier", "buy_hold"], monthly_cumulative=monthly,
                annual_mean_returns=annual)


def account(key, episode, predictions):
    sim = Simulator()
    rows = []
    bars = [Bar(**b) for b in episode["bars"]]
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        side = predictions[(key, before.available_time, after.available_time)]
        row = sim.advance([side, 1., 1., 1.], before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    events = sim.portfolio.events
    return dict(symbol=episode["symbol"], metrics=metrics(rows, events),
                directional=directional_attribution(episode, rows, events),
                baselines=baselines(episode, sim.config), rows=rows, events=events)


def performance(view, predictions, yearly, stocks):
    runs = {k: account(k, e, predictions) for k, e in view["episodes"].items()}
    if (len(predictions) != sum(len(r["rows"]) for r in runs.values())
            or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING):
        raise ValueError("complete matched prediction and holding paths required")
    result = group_metrics(runs, stocks)
    groups = result["groups"]
    hold_dd = mean(r["baselines"]["buy_hold"]["metrics"]["max_drawdown"] for r in runs.values())
    loss = sum(r["brier"] * r["rows"] for r in yearly.values())
    prior = sum(r["prior_brier"] * r["rows"] for r in yearly.values())
    skill = 1 - loss / prior
    years_better = sum(r["brier"] < r["prior_brier"] for r in yearly.values())
    economic = (min(g["excess_return"] for g in groups.values()) >= -.02
                and groups["stock"]["median_excess_return"] >= -.02
                and hold_dd - result["mean_max_drawdown"] <= .02)
    result.update(yearly=yearly, brier_skill=skill, years_better=years_better,
                  economic_passed=economic, predictive_passed=skill >= .01 and years_better >= 2,
                  requests=dict(Counter(predictions.values())), paths_sha256=digest(runs),
                  history=return_history(runs),
                  decliners=declining_stock_summary(runs, stocks))
    for key in ("costs", "turnover", "sharpe", "volatility"):
        result["mean_" + key] = mean(r["metrics"][key] for r in runs.values())
    for side in ("long", "short"):
        result[side + "_pp"] = mean(r["directional"][side + "_net_pnl"] / 1000 for r in runs.values())
    return result


def evaluate(data, payload, models):
    spec = protocol()
    if digest(data) != spec["dataset"]:
        raise ValueError("original daily simulation data required")
    view = training_window(data, original_panel_only=True)
    stocks = set(data["manifest"]["evaluation_symbols"]) - {"SPY", "QQQ", "IWM", "DIA"}
    predictions, yearly = {}, {}
    for key, arm, name, seed, (_, y), (xp, target), keys, _ in folds(validate(payload)):
        group = f"{name}-{arm}-{seed}"
        record = json.loads((models / (key + ".json")).read_text())
        if record["probe_keys_sha256"] != digest(keys):
            raise ValueError("unaligned fold")
        probabilities = predict(record["weights"], name, xp)
        batch = {tuple(k): int(s) for k, s in zip(keys, directions(probabilities), strict=True)}
        series = predictions.setdefault(group, {})
        if len(batch) != len(keys) or set(series).intersection(batch):
            raise ValueError("duplicate decision")
        series.update(batch)
        yearly.setdefault(group, {})[key[:4]] = scores(y, target, probabilities)
    results = {k: performance(view, v, yearly[k], stocks) for k, v in predictions.items()}
    gates = {}
    for name, cfg in spec["models"].items():
        for arm in spec["features"]:
            passes = 0
            for seed in cfg["seeds"]:
                cell = results[f"{name}-{arm}-{seed}"]
                base = results[f"{name}-baseline-{seed}"]
                paired = arm == "baseline" or (cell["score"] > base["score"]
                                                 and cell["brier_skill"] > base["brier_skill"])
                cell["passed"] = paired and cell["economic_passed"] and cell["predictive_passed"]
                passes += int(cell["passed"])
            gates[f"{name}-{arm}"] = dict(passing_seeds=passes, passed=passes > len(cfg["seeds"]) // 2)
    return dict(cells=results, gates=gates, development_evaluated=False, retired_test_access=False,
                performance_promotion=False)
