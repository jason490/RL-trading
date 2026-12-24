"""Continuous account replay and the preregistered payoff study gate."""

from collections import Counter
from copy import copy
from dataclasses import replace
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, digest
from rl_stocks.data.generation.datasets import normalizer_from
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.direction_classifiers import HOLDING, return_history
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.models.payoffs import directions, predict
from rl_stocks.reporting.initialization import group_metrics
from rl_stocks.training.supervised.payoff_data import FIELDS, advance, features, targets
from rl_stocks.training.supervised.payoff_runner import check_record, folds
from rl_stocks.training.supervised.payoff_spec import HORIZON, protocol


def realized_advantage(sim, bars, atr, i, choice):
    """Reporting only. Replay alternative requests without changing the live simulation."""
    branch = copy(sim)
    branch.portfolio = replace(sim.portfolio, events=[])
    short, long = targets(branch, bars, atr, i)
    return (short, 0., long)[choice + 1]


def replay(view, models, stocks, *, control=False):
    episodes = view["episodes"]
    sims = {k: Simulator() for k in episodes}
    bars = {k: [Bar(**b) for b in e["bars"]] for k, e in episodes.items()}
    dates = [b.session for b in next(iter(bars.values()))]
    if any([b.session for b in path] != dates for path in bars.values()):
        raise ValueError("aligned payoff panel required")
    rows = {k: [] for k in episodes}
    requests, transitions = Counter(), Counter()
    diagnostics = {k: [] for k in ("short", "cash", "long", "age_over_five", "age_at_most_five")}
    for i in range(0, len(dates) - 1, HORIZON):
        year = int(dates[i + 1][:4])
        norm, means, trees = models[year]
        x = [features(sims[k], bars[k][i].close, ep["features"][i]) for k, ep in episodes.items()]
        sides = [int(np.sign(sim.portfolio.quantity)) for sim in sims.values()]
        p = means[np.asarray(sides) + 1] if control else predict(trees, [norm.transform(v, FIELDS) for v in x])
        for k, side, choice, estimates in zip(episodes, sides, directions(p).tolist(), p, strict=True):
            length = min(HORIZON, len(dates) - 1 - i)
            if length == HORIZON:
                actual = realized_advantage(sims[k], bars[k], episodes[k]["atr"], i, choice)
                forecast = (estimates[0], 0., estimates[1])[choice + 1]
                row = (float(forecast), actual)
                diagnostics[("short", "cash", "long")[choice + 1]].append(row)
                age_group = "age_over_five" if sims[k].portfolio.age > 5 else "age_at_most_five"
                diagnostics[age_group].append(row)
            requests[str(choice)] += length
            transitions[f"{side} to {choice}"] += 1
            rows[k].extend(advance(sims[k], bars[k], episodes[k]["atr"], i, choice, length))
    runs = {}
    for k, ep in episodes.items():
        events = sims[k].portfolio.events
        runs[k] = dict(symbol=ep["symbol"], rows=rows[k], events=events, metrics=metrics(rows[k], events),
                       directional=directional_attribution(ep, rows[k], events),
                       baselines=baselines(ep, sims[k].config))
    if digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING:
        raise ValueError("matched holding paths changed")
    result = group_metrics(runs, stocks)
    result["chosen_payoff_diagnostics"] = {
        k: dict(blocks=len(v), mean_forecast=mean(a for a, _ in v) if v else None,
                mean_realized=mean(b for _, b in v) if v else None)
        for k, v in diagnostics.items()
    }
    history = return_history(runs)
    history["columns"] = ["position_mean" if control else "forest", "buy_hold"]
    result.update(history=history, requests=dict(requests), transitions=dict(transitions),
                  paths_sha256=digest(runs), decliners=declining_stock_summary(runs, stocks),
                  holding_drawdown=mean(r["baselines"]["buy_hold"]["metrics"]["max_drawdown"]
                                        for r in runs.values()))
    for key in ("costs", "turnover", "sharpe"):
        result["mean_" + key] = mean(r["metrics"][key] for r in runs.values())
    for side in ("long", "short"):
        result[side + "_pp"] = mean(r["directional"][side + "_return_contribution"] * 100
                                    for r in runs.values())
    return result


def gate(cells, control):
    spec = protocol()
    if set(cells) != {str(s) for s in spec["seeds"]}:
        raise ValueError("all declared seeds required")

    def assess(batch):
        annual = {}
        for year in spec["years"]:
            records = [v["yearly"][str(year)] for v in batch]
            annual[str(year)] = (mean(r["sse"] for r in records), mean(r["control_sse"] for r in records))
        skill = 1 - sum(v[0] for v in annual.values()) / sum(v[1] for v in annual.values())
        better = sum(a < b for a, b in annual.values())
        excess = [mean(v["groups"][group]["excess_return"] for v in batch) for group in ("stock", "etf")]
        median = mean(v["groups"]["stock"]["median_excess_return"] for v in batch)
        worse = mean(v["holding_drawdown"] - v["mean_max_drawdown"] for v in batch)
        gain = mean(v["score"] for v in batch) - control["score"]
        economic = gain > 0 and min(*excess, median, -worse) >= -spec["tolerance"]
        predictive = skill >= spec["minimum_skill"] and better >= spec["minimum_years"]
        return dict(skill=skill, improved_years=better, control_gain=gain, drawdown_worsening=worse,
                    stock_excess=excess[0], etf_excess=excess[1], median_stock_excess=median,
                    predictive_passed=predictive, economic_passed=economic, passed=economic and predictive)

    seeds = {k: assess([v]) for k, v in cells.items()}
    average = assess(list(cells.values()))
    count = sum(v["passed"] for v in seeds.values())
    return dict(seeds=seeds, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def evaluate(data, payload, folder):
    if digest(data) != protocol()["dataset"]:
        raise ValueError("original simulation source required")
    view = training_window(data, original_panel_only=True)
    stocks = set(data["manifest"]["evaluation_symbols"]) - set(UNIVERSE)
    models, scores = {}, {}
    for key, meta, _, (xp, y, sides) in folds(payload):
        record = json.loads((folder / (key + ".json")).read_bytes())
        trees, p = check_record(record, meta, xp)
        seed, year = str(meta["seed"]), meta["year"]
        means = np.asarray(meta["position_means"])
        models.setdefault(seed, {})[year] = (normalizer_from(meta["normalizer"]), means, trees)
        scores.setdefault(seed, {})[str(year)] = dict(
            training_rows=meta["training_rows"], probe_rows=len(y),
            sse=float(np.square(p - y).sum()), control_sse=float(np.square(means[sides + 1] - y).sum()))
    control = replay(view, models["11"], stocks, control=True)
    cells = {seed: dict(replay(view, bundle, stocks), yearly=scores[seed]) for seed, bundle in models.items()}
    return dict(cells=cells, control=control, gates=gate(cells, control), holding_sha256=HOLDING,
                development_evaluated=False, retired_test_access=False, performance_promotion=False)
