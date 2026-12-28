"""Audit all dates following majority short inventory on the two frozen panels."""

from itertools import groupby
import json

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.evaluation import june_excess as june
from rl_stocks.evaluation import monthly_excess as monthly
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.inference.bundle import checksum

REFERENCE = "41f984f7186dc1891deaae11d2965440741cc6f1bc7dec8b3b6e6df97d070485"
EXCEPTION = "2020-06-11"
OUTPUT = monthly.OUTPUT.with_name("short-clusters.json")


def indices(runs):
    dates = [r["session"] for r in next(iter(runs.values()))["rows"]]
    if (dates != sorted(set(dates)) or
            any([r["session"] for r in run["rows"]] != dates for run in runs.values())):
        raise ValueError("common chronological calendar required")
    inventory = np.asarray([[r["quantity"] for r in run["rows"]] for run in runs.values()])
    selected = np.flatnonzero((inventory[:, :-1] < 0).sum(axis=0)*2 > len(runs))+1
    return dates, selected.tolist()


def pool(items):
    dates = sorted({d for row in items for d in row})
    totals = {k: sum(v[k] for row in items for v in row.values())/len(items)
              for k in ("net", "holding", "excess", "long", "short")}
    return dict(**totals, distinct_dates=len(dates), windows=sum(map(len, items)),
                positive_short=sum(v["short"] > 0 for row in items for v in row.values()),
                ahead=sum(v["excess"] > 0 for row in items for v in row.values()),
                dates=dates)


def summarize(rows):
    def omit(day):
        return pool([{k: v for k, v in row.items() if k != day} for row in rows])

    return dict(all=pool(rows), without_june_11=omit(EXCEPTION),
                excluding_june=pool([{k: v for k, v in row.items() if not k.startswith("2020-06")}
                                     for row in rows]))


def evaluate(panel, runs, expected):
    dates, ids = indices(runs)
    daily = {}
    for i in ids:
        parts = [june.contribution(panel[k], r, i, i+1) for k, r in runs.items()]
        daily[dates[i]] = june.summary(parts)
    if daily.get(EXCEPTION) != expected:
        raise ValueError("known June result not reproduced")
    clusters = [[dates[i] for _, i in group] for _, group in groupby(enumerate(ids), lambda x: x[1]-x[0])]
    return dict(days=daily, clusters=clusters, **summarize([daily]))


def audit():
    if checksum(june.OUTPUT) != REFERENCE or checksum(monthly.transfer.OUTPUT) != monthly.SOURCE:
        raise ValueError("unchanged daily and full paths required")
    known = json.loads(june.OUTPUT.read_bytes())["groups"]
    refs = json.loads(monthly.transfer.OUTPUT.read_bytes())["cells"]
    results = {"original": {}, "transfer": {}}
    for key, original, extra, table, identity, _ in monthly.transfer.scenarios(only="directional-separated"):
        seed = key.rsplit("-", 1)[1]
        ref = refs[key]
        if identity != ref["original_paths_sha256"]:
            raise ValueError("changed policy")
        sides = requests({**original, **extra}, table)
        for name, panel, paths, held in (("original", original, identity, HOLDING),
                                         ("transfer", extra, ref["paths_sha256"], ref["holding_sha256"])):
            runs = june.replay(panel, sides, paths, held)
            results[name][seed] = evaluate(panel, runs, known[name]["seeds"][seed]["day"])
            print(name, seed, "reconciled", flush=True)
    for group in results.values():
        if set(group) != {str(s) for s in monthly.choice.protocol()["seeds"]}:
            raise ValueError("all seeds required")
    pooled = {name: summarize([row["days"] for row in group.values()]) for name, group in results.items()}
    return dict(groups=results, pooled=pooled, reference=REFERENCE, training_performed=False,
                retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
