"""Attribute the dominant month on unchanged, verified separated ridge paths."""

import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation import monthly_excess as monthly
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.evaluation.drawdown_windows import split_sides
from rl_stocks.inference.bundle import checksum

REFERENCE = "cd65962aaca0b3fe67debc5ea46235dc66782ad4b90bce10ebe76c2e72f52455"
OUTPUT = monthly.OUTPUT.with_name("june.json")


def contribution(episode, run, start, end):
    """Use exclusive left close and inclusive right close, scaling all changes by initial capital."""
    capital = SimulationConfig().initial_equity
    model = run["rows"]
    hold = run["baselines"]["buy_hold"]["rows"]
    if not 0 < start < end <= len(model) or len(model) != len(hold):
        raise ValueError("matched closed intervals required")
    legs = split_sides(episode, run, start, end, capital)
    left, right = model[start-1], model[end-1]
    active = 100*(right["equity"]-left["equity"])/capital
    baseline = 100*(hold[end-1]["equity"]-hold[start-1]["equity"])/capital
    np.testing.assert_allclose(sum(legs.values()), active, atol=1e-8, rtol=0)
    return dict(**legs, net=active, holding=baseline, excess=active-baseline,
                inherited_short=int(left["quantity"] < 0), short_requested=int(model[start]["raw_action"][0] < 0))


def summary(records):
    counts = ("inherited_short", "short_requested")
    return {**{k: mean(r[k] for r in records) for k in records[0] if k not in counts},
            **{k: sum(r[k] for r in records) for k in counts}, "accounts": len(records),
            "positive_short": sum(r["short"] > 0 for r in records),
            "ahead": sum(r["excess"] > 0 for r in records)}


def replay(panel, sides, paths, held):
    runs = {k: account(k, e, sides) for k, e in panel.items()}
    if (digest(runs) != paths or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != held):
        raise ValueError("source paths changed")
    return runs


def june(runs):
    dates = [r["session"] for r in next(iter(runs.values()))["rows"]]
    if any(dates != [r["session"] for r in run["rows"]] for run in runs.values()):
        raise ValueError("unmatched calendar")
    indices = [i for i, d in enumerate(dates) if d.startswith("2020-06")]
    if len(indices) != 22 or not indices[0] or dates != sorted(set(dates)):
        raise ValueError("complete June 2020 required")
    pairs = []
    for r in runs.values():
        x, h = r["rows"], r["baselines"]["buy_hold"]["rows"]
        pairs.append([((x[i]["equity"]-x[i-1]["equity"])-(h[i]["equity"]-h[i-1]["equity"]))
                      for i in indices])
    daily = np.mean(pairs, axis=0)*100/SimulationConfig().initial_equity
    return dates, indices, daily


def audit():
    if (checksum(monthly.OUTPUT) != REFERENCE or checksum(monthly.transfer.OUTPUT) != monthly.SOURCE):
        raise ValueError("verified curves required")
    report = json.loads(monthly.OUTPUT.read_bytes())
    refs = json.loads(monthly.transfer.OUTPUT.read_bytes())["cells"]
    name = "directional-separated"
    data = {}
    for key, original, extra, table, identity, _ in monthly.transfer.scenarios(only=name):
        seed = key.rsplit("-", 1)[1]
        ref = refs[key]
        if identity != ref["original_paths_sha256"]:
            raise ValueError("mismatched original accounts")
        sides = requests({**original, **extra}, table)
        for group, panel, paths, held in (("original", original, identity, HOLDING),
                                          ("transfer", extra, ref["paths_sha256"], ref["holding_sha256"])):
            runs = replay(panel, sides, paths, held)
            dates, indices, daily = june(runs)
            expected = report["panels"][group][name]["seeds"][seed]["monthly_pp"]["2020-06"]
            np.testing.assert_allclose(daily.sum(), expected, atol=1e-8, rtol=0)
            trimmed = {}
            for k, r in runs.items():
                end = indices[-1]+1
                selected = ("equity", "quantity", "borrow_cost", "session", "raw_action")
                compact = [{n: row[n] for n in selected} for row in r["rows"][:end]]
                trimmed[k] = dict(rows=compact, events=[e for e in r["events"] if e["time"][:10] <= dates[end-1]],
                                  baselines={"buy_hold": {"rows": r["baselines"]["buy_hold"]["rows"][:end]}})
            data.setdefault(group, {})[seed] = (panel, trimmed, dates, indices, daily)
            print(key, group, "verified", flush=True)
    result = {}
    for group, entries in data.items():
        if set(entries) != {str(s) for s in monthly.choice.protocol()["seeds"]}:
            raise ValueError("complete seeds required")
        daily = np.mean([item[-1] for item in entries.values()], axis=0)
        best = int(daily.argmax())
        pooled = {"day": [], "month": []}
        seeds = {}
        for seed, (panel, runs, dates, indices, gains) in entries.items():
            days = [dates[i] for i in indices]
            sessions = dict(zip(days, gains.tolist(), strict=True))
            i = indices[best]
            row = dict(daily_excess=sessions, individual_best=days[gains.argmax()])
            for label, start, end in (("day", i, i+1), ("month", indices[0], indices[-1]+1)):
                batch = [contribution(panel[k], r, start, end) for k, r in runs.items()]
                row[label] = summary(batch)
                pooled[label].extend(batch)
            seeds[seed] = row
        full = report["panels"][group][name]["seed_mean"]["excess"]
        aggregate = {k: summary(v) for k, v in pooled.items()}
        np.testing.assert_allclose([aggregate["day"]["excess"], aggregate["month"]["excess"]],
                                   [daily.max(), daily.sum()], atol=1e-8, rtol=0)
        result[group] = dict(seeds=seeds, strongest=days[best], full=full, excluding_day=full-daily.max(),
                             excluding_three_june_days=full-np.sort(daily)[-3:].sum(), **aggregate)
    return dict(groups=result, reference=REFERENCE, training_performed=False,
                retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2)+"\n").encode())
