"""Check existing directional confidence against executable out-of-fold payoffs."""

import json

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation import directional_choice as choice
from rl_stocks.evaluation import stock_transfer as transfer
from rl_stocks.training.supervised import carry_data as carry
from rl_stocks.training.supervised.carry_spec import PAYLOAD, ROOT

OUTPUT = ROOT / "results/forecast-reliability-2026-12-28/diagnostic.json"


def classify(payoffs):
    """Return the raw sign and whether both priors produce the same request."""
    requests = choice.directional(payoffs)
    spread = payoffs[:, :, 1] - payoffs[:, :, 0]
    return np.column_stack((np.sign(spread.mean(axis=0)).astype(int), requests[:, 0] == requests[:, 2]))


def labels(episodes):
    rows = {}
    for key, episode in episodes.items():
        bars = [Bar(**b) for b in episode["bars"]]
        if episode["split"] != "train" or len(bars) != len(episode["atr"]):
            raise ValueError("aligned training episodes required")
        for i in range(len(bars)-2):
            before, entry, exit_bar = bars[i:i+3]
            k = (key, before.available_time, entry.available_time)
            if k in rows:
                raise ValueError("duplicate label")
            y = carry.outcome(before, entry, exit_bar, episode["atr"][i])
            june = any(b.session.startswith("2020-06") for b in (entry, exit_bar))
            rows[k] = (y, june)
    return rows


def score(predicted, actual):
    n = len(actual)
    correct = int(np.sum((predicted == actual) & (actual != 0)))
    long_wins = int(np.sum(actual > 0))
    return dict(rows=n, correct=correct, always_long=long_wins,
                forecast_ties=int(np.sum(predicted == 0)), outcome_ties=int(np.sum(actual == 0)),
                accuracy=correct/n if n else None, long_accuracy=long_wins/n if n else None)


def describe(rows):
    predicted, decisive, actual, june, year = np.asarray(rows, dtype=int).T

    def groups(mask):
        result = {}
        for name, flag in (("decisive", 1), ("uncertain", 0)):
            ids = mask & (decisive == flag)
            item = score(predicted[ids], actual[ids])
            for side, s in (("short", -1), ("long", 1)):
                group = ids & (predicted == s)
                item[side] = score(predicted[group], actual[group])
            result[name] = item
        return result

    return {"all": groups(year > 0), "outside_june": groups(june == 0),
            **{str(y): groups(year == y) for y in sorted(set(year))}}


def audit():
    spec = transfer.protocol()
    root = ROOT / "data/datasets"
    original, extra = transfer.panels(read_dataset(root / spec["dataset"]))
    calendar = next(iter(original.values()))["bars"]
    if [calendar[1]["session"], calendar[-1]["session"]] != spec["period"]:
        raise ValueError("changed calendar")
    payload = read_dataset(root / PAYLOAD)
    windows, rows = transfer.transfer_rows(extra, calendar, transfer.context(payload["rows"], original))
    report, tables = transfer.forecasts("separated", payload, original, rows, choice=classify)
    panel = {**original, **windows}
    targets = labels(panel)
    reference = {tuple(r[:3]): r[5] for r in payload["rows"] if r[2][:4] in rows and r[5] is not None}
    if ({k: y for k, (y, _) in targets.items() if k[0] in original} != reference
            or set(tables) != set(spec["seeds"])):
        raise ValueError("unaligned original outcomes or missing seed")
    final = calendar[-1]["available_time"]
    groups = {"original_stocks": {k for k, e in original.items() if e["symbol"] not in UNIVERSE},
              "etfs": {k for k, e in original.items() if e["symbol"] in UNIVERSE},
              "additional_stocks": set(windows)}
    result = {}
    for seed, table in tables.items():
        if {k for k in table if k[2] != final} != set(targets) or len(table) != len(targets)+len(panel):
            raise ValueError("missing or unmatched forecasts")
        result[seed] = {}
        for name, keys in groups.items():
            batch = [(*table[k], np.sign(y[1]-y[0]), june, int(k[2][:4]))
                     for k, (y, june) in targets.items() if k[0] in keys]
            result[seed][name] = describe(batch)
    return dict(seeds=result, dataset=spec["dataset"], payload=PAYLOAD, period=spec["period"],
                source=transfer.carry_concentration.EVALUATION, session=report["session"],
                labels_sha256=digest(sorted(targets.items())), scored_per_seed=len(targets),
                training_performed=False, retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
