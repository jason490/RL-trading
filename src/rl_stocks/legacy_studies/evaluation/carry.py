"""Out-of-fold forecast errors and continuous execution of frozen daily requests."""

from collections import Counter
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.evaluation.direction import declining_stock_summary
from rl_stocks.evaluation.direction_classifiers import HOLDING, account, return_history
from rl_stocks.evaluation.downside import replay
from rl_stocks.evaluation.exposure_attribution import aggregate, reconcile
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.reporting.initialization import group_metrics
from rl_stocks.training.supervised.carry_data import folds
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.carry_spec import protocol


def score(forecast, y, prior):
    p = forecast[:len(y)]
    squared = np.square(p - y)
    ref = np.square(prior - y)
    return dict(rows=len(y), full_sse=float(squared[:, :2].sum()), overnight_sse=float(squared[:, 2:].sum()),
                prior_full_sse=float(ref[:, :2].sum()), prior_overnight_sse=float(ref[:, 2:].sum()),
                mean_return=y.mean(axis=0).tolist(), mean_forecast=p.mean(axis=0).tolist())


def gate(cells, constant):
    spec = protocol()
    seeds = [str(s) for s in spec["seeds"]]
    if set(cells) != {f"{arm}-{s}" for arm in spec["arms"] for s in seeds}:
        raise ValueError("all carry forecasts required")

    def assess(subset):
        full = [cells[f"separated-{s}"] for s in subset]
        base = [cells[f"daily-{s}"] for s in subset]

        def errors(batch, field):
            return np.array([mean(v["yearly"][str(y)][field] for v in batch) for y in spec["years"]])

        comparisons = {}
        for target in ("overnight", "full"):
            key = target + "_sse"
            err = errors(full, key)
            for name, ref in (("prior", errors(full, "prior_" + key)), ("daily", errors(base, key))):
                if not ref.sum() > 0:
                    raise ValueError("positive benchmark error required")
                comparisons[target + "_" + name] = dict(skill=float(1 - err.sum()/ref.sum()),
                                                         better_years=int(np.sum(err < ref)))
        predictive = comparisons["full_daily"]["skill"] > 0 and all(
            comparisons[k]["skill"] >= spec["minimum_skill"]
            and comparisons[k]["better_years"] >= spec["minimum_years"]
            for k in ("overnight_daily", "overnight_prior"))
        stock, etf = [mean(v["groups"][g]["excess_return"] for v in full) for g in ("stock", "etf")]
        median = mean(v["groups"]["stock"]["median_excess_return"] for v in full)
        worse = mean(v["holding_drawdown"] - v["mean_max_drawdown"] for v in full)
        net = mean(v["score"] for v in full)
        gain = net - mean(v["score"] for v in base)
        control = net - constant["score"]
        economic = min(gain, control) > 0 and min(stock, etf, median, -worse) >= -spec["tolerance"]
        return dict(comparisons=comparisons, stock_excess=stock, etf_excess=etf, median_stock_excess=median,
                    gain_daily=gain, gain_constant=control, drawdown_worsening=worse, predictive_passed=predictive,
                    economic_passed=economic, passed=economic and predictive)

    individual = {s: assess([s]) for s in seeds}
    average = assess(seeds)
    count = sum(v["passed"] for v in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def requests(episodes, table):
    sides = {}
    for key, episode in episodes.items():
        side = 1
        bars = episode["bars"]
        for before, after in zip(bars, bars[1:]):
            identity = key, before["available_time"], after["available_time"]
            side = table[identity][side+1]
            sides[identity] = side
    if set(sides) != set(table):
        raise ValueError("unmatched transition")
    return sides


def simulate(view, table, yearly, stocks):
    episodes = view["episodes"]
    sides = requests(episodes, table)
    runs = {k: account(k, e, sides) for k, e in episodes.items()}
    if len(sides) != 19136 or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING:
        raise ValueError("holding paths changed")
    result = group_metrics(runs, stocks)
    history = return_history(runs)
    history["columns"] = ["carry", "buy_hold"]
    result.update(yearly=yearly, paths_sha256=digest(runs), history=history,
                  requests={str(k): v for k, v in Counter(sides.values()).items()},
                  attribution=aggregate([reconcile(episodes[k], r) for k, r in runs.items()]),
                  decliners=declining_stock_summary(runs, stocks),
                  holding_drawdown=mean(r["baselines"]["buy_hold"]["metrics"]["max_drawdown"]
                                        for r in runs.values()))
    for key in ("costs", "turnover", "sharpe", "volatility"):
        result["mean_" + key] = mean(r["metrics"][key] for r in runs.values())
    for side in ("long", "short"):
        result[side + "_pp"] = mean(r["directional"][side + "_return_contribution"] * 100
                                    for r in runs.values())
    return result


def evaluate(data, payload, folder):
    if digest(data) != protocol()["dataset"]:
        raise ValueError("original daily source required")
    view = training_window(data, original_panel_only=True)
    stocks = set(data["manifest"]["evaluation_symbols"]) - set(UNIVERSE)
    tables, yearly = {}, {}
    for key, meta, _, (xp, y), _ in folds(payload):
        record = json.loads((folder / (key + ".json")).read_bytes())
        p, decisions = check_record(record, meta, xp)
        group, year = f"{meta['arm']}-{meta['seed']}", str(meta["year"])
        keys = [r[:3] for r in payload["rows"] if r[2][:4] == year]
        if digest(keys) != meta["keys_sha256"]:
            raise ValueError("carry fold mismatch")
        table = tables.setdefault(group, {})
        for identity, row in zip(keys, decisions.tolist(), strict=True):
            if tuple(identity) in table:
                raise ValueError("duplicate decision")
            table[tuple(identity)] = row
        yearly.setdefault(group, {})[year] = score(p, y, np.asarray(meta["prior"]))
    constant = replay(view, stocks, {})
    cells = {k: simulate(view, table, yearly[k], stocks) for k, table in tables.items()}
    return dict(cells=cells, constant_long=constant, gates=gate(cells, constant), holding_sha256=HOLDING,
                development_evaluated=False, retired_test_access=False, performance_promotion=False)
