"""Out-of-fold stock-specific forecast diagnostics and paired performance checks."""

from collections import Counter
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.carry import requests, score
from rl_stocks.evaluation.carry_concentration import STUDY, concentration
from rl_stocks.evaluation.carry_errors import rank_correlation
from rl_stocks.evaluation.direction import declining_stock_summary
from rl_stocks.evaluation.direction_classifiers import HOLDING, account, return_history
from rl_stocks.evaluation.downside import replay
from rl_stocks.evaluation.exposure_attribution import aggregate, reconcile
from rl_stocks.evaluation.payoff_errors import components
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.initialization import group_metrics
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.peer import folds, protocol


def diagnostics(keys, pred, y, prior, stocks):
    metrics = score(pred, y, prior)
    idx = [i for i, k in enumerate(keys[:len(y)]) if k[0] in stocks]
    ids = [(*keys[i], None, "flat") for i in idx]
    target = y[idx, :2]
    forecast = pred[idx, :2]
    metrics.update(within=components(ids, forecast-target, len(stocks))["within"],
                   prior_within=components(ids, prior[:2]-target, len(stocks))["within"],
                   ranks=rank_correlation(ids, forecast, target, stocks))
    return metrics


def assess(rows, controls, constant, panel, symbols, dates):
    spec = protocol()

    def yearly(batch, metric):
        return np.array([mean(v["yearly"][str(year)][metric] for v in batch) for year in spec["years"]])

    def ranks(batch):
        stats = [v["ranks"] for cell in batch for v in cell["yearly"].values()]
        if any(r["undefined"] for r in stats):
            raise ValueError("full rank coverage required")
        return sum(r["valid"]*r["mean"] for r in stats) / sum(r["valid"] for r in stats)

    within, base, prior = yearly(rows, "within"), yearly(controls, "within"), yearly(rows, "prior_within")
    if min(base.sum(), prior.sum()) <= 0:
        raise ValueError("positive control errors required")
    better = int((within < base).sum())
    rank, control_rank = ranks(rows), ranks(controls)
    predictive = bool(within.sum() < min(base.sum(), prior.sum()) and better >= spec["minimum_years"]
                      and rank > max(control_rank, 0))
    stock, etf = [mean(r["groups"][g]["excess_return"] for r in rows) for g in ("stock", "etf")]
    median = mean(r["groups"]["stock"]["median_excess_return"] for r in rows)
    worse = mean(r["holding_drawdown"] - r["mean_max_drawdown"] for r in rows)
    net = mean(r["score"] for r in rows)
    gain = net - mean(r["score"] for r in controls)
    sensitivity = concentration(panel, symbols, dates)
    np.testing.assert_allclose(sensitivity["total_pp"], gain*100, rtol=0, atol=1e-8)
    economic = (net > constant["score"] and gain > 0 and sensitivity["excluding_best_date_pp"] > 0
                and min(stock, etf, median, -worse) >= -spec["tolerance"])
    return dict(stock_excess=stock, etf_excess=etf, median_stock_excess=median,
                drawdown_worsening=worse, gain_absolute=gain, gain_constant=net-constant["score"],
                rank=rank, control_rank=control_rank, better_years=better,
                skill_absolute=float(1-within.sum()/base.sum()), skill_prior=float(1-within.sum()/prior.sum()),
                sensitivity=sensitivity, predictive_passed=predictive, economic_passed=economic,
                passed=predictive and economic)


def gate(cells, constant, flows, symbols, dates):
    spec = protocol()
    seeds = [str(s) for s in spec["seeds"]]
    expected = {f"{arm}-{s}" for arm in spec["arms"] for s in seeds}
    if set(cells) != expected or set(flows) != expected:
        raise ValueError("complete paired peer matrix required")

    def group(subset):
        panel = np.mean([flows["peer-"+s] - flows["absolute-"+s] for s in subset], axis=0)
        return assess([cells["peer-"+s] for s in subset], [cells["absolute-"+s] for s in subset],
                      constant, panel, symbols, dates)

    individual = {s: group([s]) for s in seeds}
    average = group(seeds)
    count = sum(v["passed"] for v in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def replay_cell(view, table, yearly, stocks, dates):
    episodes = view["episodes"]
    sides = requests(episodes, table)
    runs = {k: account(k, e, sides) for k, e in episodes.items()}
    if len(sides) != 19136 or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING:
        raise ValueError("peer holding paths changed")
    capital = SimulationConfig().initial_equity
    changes = []
    for run in runs.values():
        if [r["session"] for r in run["rows"]] != dates:
            raise ValueError("unmatched peer dates")
        changes.append([(r["equity"]-r["previous_equity"])*100/capital for r in run["rows"]])
    result = group_metrics(runs, stocks)
    history = return_history(runs)
    history["columns"] = ["model", "buy_hold"]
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
    return result, np.asarray(changes)


def evaluate(data, payload, folder):
    spec = protocol()
    if digest(data) != spec["dataset"] or checksum(STUDY / "evaluation.json") != spec["reference"]:
        raise ValueError("original price panel and daily comparison required")
    original = json.loads((STUDY / "evaluation.json").read_bytes())
    view = training_window(data, original_panel_only=True)
    episodes = view["episodes"]
    symbols = [e["symbol"] for e in episodes.values()]
    stocks = set(symbols) - set(UNIVERSE)
    stock_keys = {k for k, e in episodes.items() if e["symbol"] in stocks}
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    tables, yearly, cells, flows = {}, {}, {}, {}
    for key, meta, _, (xp, y), _ in folds(payload):
        record = json.loads((folder / (key + ".json")).read_bytes())
        pred, decisions = check_record(record, meta, xp)
        group, year = f"{meta['arm']}-{meta['seed']}", str(meta["year"])
        keys = [r[:3] for r in payload["rows"] if r[2][:4] == year]
        if digest(keys) != meta["keys_sha256"]:
            raise ValueError("peer forecast identity changed")
        table = tables.setdefault(group, {})
        for identity, row in zip(keys, decisions.tolist(), strict=True):
            if tuple(identity) in table:
                raise ValueError("duplicate peer decision")
            table[tuple(identity)] = row
        yearly.setdefault(group, {})[year] = diagnostics(keys, pred, y, np.asarray(meta["prior"]), stock_keys)
    constant = replay(view, stocks, {})
    if constant["paths_sha256"] != original["constant_long"]["paths_sha256"]:
        raise ValueError("always-long paths changed")
    for group, table in tables.items():
        cell, flows[group] = replay_cell(view, table, yearly[group], stocks, dates)
        if group.startswith("absolute-"):
            ref = original["cells"][group.replace("absolute-", "daily-")]
            if cell["paths_sha256"] != ref["paths_sha256"]:
                raise ValueError("absolute payoff paths differ from original daily control")
        cells[group] = cell
    return dict(cells=cells, constant_long=constant, gates=gate(cells, constant, flows, symbols, dates),
                holding_sha256=HOLDING, daily_reference_sha256=spec["reference"],
                development_evaluated=False, retired_test_access=False, performance_promotion=False)
