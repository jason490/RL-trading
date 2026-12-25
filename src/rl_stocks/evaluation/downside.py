"""Forecast scoring and continuous, matched five-session downside replay."""

from collections import Counter
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.data.generation.datasets import normalizer_from
from rl_stocks.evaluation.direction import declining_stock_summary
from rl_stocks.evaluation.direction_classifiers import HOLDING, account, return_history
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.models.downside import positions, predict
from rl_stocks.reporting.initialization import group_metrics
from rl_stocks.training.supervised.downside_data import fields, folds, select
from rl_stocks.training.supervised.downside_runner import check_record
from rl_stocks.training.supervised.downside_spec import protocol
from rl_stocks.training.supervised.payoff_spec import HORIZON


def score(y, p, prior):
    choices = positions(p)
    high = choices != 1
    long_loss = y[:, 1] == 1
    return dict(rows=len(y), loss_counts=y.sum(axis=0).tolist(),
                average_probability=p.mean(axis=0).tolist(),
                sse=float(np.square(p - y).sum()), prior_sse=float(np.square(prior - y).sum()),
                side_sse=np.square(p - y).sum(axis=0).tolist(),
                high_risk=int(high.sum()), flagged_losses=int((long_loss & high).sum()),
                short_requests=int((choices == -1).sum()),
                short_losses=int(((choices == -1) & (y[:, 0] == 1)).sum()))


def final_direction(model, features):
    arm, norm, weights = model
    x = norm.transform(select(features, arm), fields(arm))
    return int(positions(predict(weights, [x]))[0])


def replay(view, stocks, forecasts, final_model=None, *, decide=final_direction, label="downside"):
    requests, used = {}, set()
    for key, ep in view["episodes"].items():
        bars = ep["bars"]
        for i in range(0, len(bars) - 1, HORIZON):
            end = min(i + HORIZON, len(bars) - 1)
            if final_model is None:
                side = 1
            elif end - i == HORIZON:
                identity = (key, bars[i]["available_time"], bars[i + 1]["session"], bars[end]["available_time"])
                side = forecasts[identity]
                used.add(identity)
            else:
                side = decide(final_model, ep["features"][i])
            for j in range(i, end):
                requests[key, bars[j]["available_time"], bars[j + 1]["available_time"]] = side
    if used != set(forecasts) or len(requests) != 19136:
        raise ValueError("unmatched risk predictions or execution panel")
    runs = {k: account(k, e, requests) for k, e in view["episodes"].items()}
    if digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING:
        raise ValueError("matched holding paths changed")
    result = group_metrics(runs, stocks)
    history = return_history(runs)
    history["columns"] = [label if final_model else "constant_long", "buy_hold"]
    result.update(history=history, requests={str(k): v for k, v in Counter(requests.values()).items()},
                  paths_sha256=digest(runs), decliners=declining_stock_summary(runs, stocks),
                  holding_drawdown=mean(r["baselines"]["buy_hold"]["metrics"]["max_drawdown"]
                                        for r in runs.values()))
    for key in ("costs", "turnover", "sharpe"):
        result["mean_" + key] = mean(r["metrics"][key] for r in runs.values())
    for side in ("long", "short"):
        result[side + "_pp"] = mean(r["directional"][side + "_return_contribution"] * 100
                                    for r in runs.values())
    return result


def gate(cells, constant, *, spec=None):
    spec = protocol() if spec is None else spec
    seeds = [str(s) for s in spec["seeds"]]
    if set(cells) != {f"{arm}-{seed}" for arm in spec["arms"] for seed in seeds}:
        raise ValueError("all paired risk seeds required")

    def assess(subset):
        daily = [cells["daily-" + s] for s in subset]
        vol = [cells["volatility-" + s] for s in subset]

        def errors(batch, key):
            return np.array([mean(v["yearly"][str(y)][key] for v in batch) for y in spec["years"]])

        loss = errors(daily, "sse")
        comparisons = {}
        for name, ref in (("prior", errors(daily, "prior_sse")), ("volatility", errors(vol, "sse"))):
            if not ref.sum() > 0:
                raise ValueError("nonzero reference error required")
            comparisons[name] = dict(skill=float(1 - loss.sum() / ref.sum()),
                                     better_years=int(np.sum(loss < ref)))
        predictive = all(c["skill"] >= spec["minimum_skill"] and c["better_years"] >= spec["minimum_years"]
                         for c in comparisons.values())
        excess = [mean(v["groups"][g]["excess_return"] for v in daily) for g in ("stock", "etf")]
        median = mean(v["groups"]["stock"]["median_excess_return"] for v in daily)
        worse = mean(v["holding_drawdown"] - v["mean_max_drawdown"] for v in daily)
        net = mean(v["score"] for v in daily)
        gain_vol = net - mean(v["score"] for v in vol)
        gain_long = net - constant["score"]
        economic = min(gain_vol, gain_long) > 0 and min(*excess, median, -worse) >= -spec["tolerance"]
        return dict(comparisons=comparisons, gain_volatility=gain_vol, gain_constant=gain_long,
                    stock_excess=excess[0], etf_excess=excess[1], median_stock_excess=median,
                    drawdown_worsening=worse, predictive_passed=predictive, economic_passed=economic,
                    passed=economic and predictive)

    individual = {s: assess([s]) for s in seeds}
    average = assess(seeds)
    count = sum(v["passed"] for v in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def evaluate(data, payload, folder):
    if digest(data) != protocol()["dataset"]:
        raise ValueError("original daily source required")
    view = training_window(data, original_panel_only=True)
    stocks = set(data["manifest"]["evaluation_symbols"]) - set(UNIVERSE)
    forecasts, yearly, final = {}, {}, {}
    for key, meta, _, (xp, y), _ in folds(payload):
        record = json.loads((folder / (key + ".json")).read_bytes())
        p = check_record(record, meta, xp)
        arm, year = meta["arm"], str(meta["year"])
        group = f"{arm}-{meta['seed']}"
        keys = [r[:4] for r in payload["rows"] if r[2][:4] == year]
        if digest(keys) != meta["keys_sha256"]:
            raise ValueError("risk fold identity mismatch")
        target = forecasts.setdefault(group, {})
        for identity, side in zip(keys, positions(p).tolist(), strict=True):
            if tuple(identity) in target:
                raise ValueError("duplicate risk decision")
            target[tuple(identity)] = side
        yearly.setdefault(group, {})[year] = score(y, p, np.asarray(meta["prior"]))
        if year == "2020":
            final[group] = arm, normalizer_from(meta["normalizer"]), record["weights"]
    constant = replay(view, stocks, {})
    cells = {k: dict(replay(view, stocks, v, final[k]), yearly=yearly[k]) for k, v in forecasts.items()}
    return dict(cells=cells, constant_long=constant, gates=gate(cells, constant), holding_sha256=HOLDING,
                development_evaluated=False, retired_test_access=False, performance_promotion=False)
