"""Replay six locked models on all 22 November additions, separating shorter listings."""

from collections import defaultdict
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import normalizer_from, read_dataset
from rl_stocks.data.storage.immutable import load
from rl_stocks.data.validation.expanded_transfer import PROTOCOL, ROOT, load_additions, protocol
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation import directional_choice, policy_breadth, policy_trees, sector_breadth
from rl_stocks.evaluation import sector_diagnostics, stock_transfer
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.policy_trees import predict
from rl_stocks.training.supervised import carry_data, horizon, policy_trees_spec as policy
from rl_stocks.training.supervised.policy_trees_data import folds
from rl_stocks.training.supervised.policy_trees_runner import check_record

OUTPUT = ROOT / "results/expanded-transfer-2026-12-30"


def inputs(spec):
    data = read_dataset(ROOT / "data/datasets" / spec["dataset"])
    original, others = stock_transfer.panels(data)
    known = {e["symbol"] for e in (*original.values(), *others.values())}
    snapshot = data["manifest"]["snapshot"]
    del data, others
    raw, _ = load(ROOT / "data/raw/universe-expansion" / snapshot)
    spy = [b for b in raw if b.symbol == "SPY" and b.session <= spec["complete"][1]]
    del raw
    extra, coverage = load_additions(known, spy)
    calendar = next(iter(original.values()))["bars"]
    carry = read_dataset(ROOT / "data/datasets" / carry_data.PAYLOAD)
    market = stock_transfer.context(carry["rows"], original)
    groups, rows = {}, defaultdict(list)
    for label in ("complete", "shorter"):
        group = {k: v for k, v in extra.items() if (v["symbol"] in spec["shorter_symbols"])
                 == (label == "shorter")}
        start = next(i for i, b in enumerate(calendar) if b["session"] == spec[label][0])
        if (start-1) % policy.protocol()["sessions"] or calendar[-1]["session"] != spec[label][1]:
            raise ValueError("common policy-tree anchor required")
        groups[label], values = stock_transfer.transfer_rows(group, calendar[start-1:], market)
        for year, part in values.items():
            rows[year].extend(part)
    if len(groups["complete"]) != 20 or len(groups["shorter"]) != 2:
        raise ValueError("reviewed short and complete panels required")
    return original, carry, coverage, groups, rows


def policy_weights(rows, windows, spec):
    report = policy_breadth.source()
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/policy_trees"
    payload = read_dataset(ROOT / "data/datasets" / policy.PAYLOAD)
    if (policy_breadth.EVALUATION != spec["prior"] or policy_trees.RIDGE != spec["ridge"]
            or report["seeds"] != spec["seeds"] or report["period"] != spec["complete"]):
        raise ValueError("original policy results required")
    policy_trees.reference(policy.protocol())
    expected = set()
    for panel in windows.values():
        for k, episode in panel.items():
            bars = episode["bars"]
            expected.update((k, bars[i]["available_time"], bars[i+1]["available_time"])
                            for i in range(0, len(bars)-1, policy.protocol()["sessions"]))
    tables = defaultdict(dict)
    for name, meta, _, (xp, _), _ in folds(payload):
        path = folder / (name+".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("changed tree ensemble")
        record = json.loads(path.read_bytes())
        check_record(record, meta, xp)
        norm = normalizer_from(meta["normalizer"])
        year = str(meta["year"])
        timed = {tuple(r[1:3]) for r in payload["rows"] if r[2][:4] == year}
        values = [(k, norm.transform(x, carry_data.FIELDS)) for k, x in rows[year] if k[1:] in timed]
        ids, x = zip(*values, strict=True)
        chosen = predict(record["trees"], x, len(carry_data.FIELDS)).argmax(axis=1)
        tables[meta["seed"]].update((k, payload["actions"][i]) for k, i in zip(ids, chosen, strict=True))
    if any(set(tables[s]) != expected for s in spec["seeds"]):
        raise ValueError("policy anchors or listing calendars changed")
    return tables


def scenarios(original, carry, groups, rows, spec):
    for arm in spec["arms"]:
        if arm == "policy":
            yield arm, policy_weights(rows, groups, spec)
            continue
        family = arm.split("-")[-1]
        payload = read_dataset(ROOT / "data/datasets" / horizon.PAYLOAD) if family == "one" else carry
        choice = directional_choice.directional if arm.startswith("directional") else None
        _, tables = stock_transfer.forecasts(family, payload, original, rows, choice=choice)
        yield arm, tables


def leaders(records):
    values = {k: v["net"] for k, v in records.items()}
    values["holding"] = next(iter(records.values()))["holding"]
    return sorted(k for k, v in values.items() if v == max(values.values()))


def summarize(panel, arm, tables, seeds):
    dates = [b["session"] for b in next(iter(panel.values()))["bars"][1:]]
    observations, changes, paired = defaultdict(list), defaultdict(list), {}
    config = SimulationConfig()
    for seed in seeds:
        table = {k: v for k, v in tables[seed].items() if k[0] in panel}
        if arm == "policy":
            runs = {k: policy_trees.accounts(e, k, table, config) for k, e in panel.items()}
        else:
            sides = requests(panel, table)
            runs = {k: account(k, e, sides) for k, e in panel.items()}
        for run in runs.values():
            stats, daily = sector_diagnostics.returns(run, dates)
            observations[run["symbol"]].append(stats)
            changes[run["symbol"]].append(daily)
        baseline = {k: r["baselines"]["buy_hold"] for k, r in runs.items()}
        paired[str(seed)] = dict(holding_sha256=digest(baseline), paths_sha256=digest(runs),
                                 **policy_trees.summarize(runs))
    mean_paths = {k: np.mean(v, axis=0) for k, v in changes.items()}
    summary = sector_breadth.summarize(observations, mean_paths, dates)
    symbols = {k: sector_breadth.summarize({k: v}, mean_paths, dates) for k, v in observations.items()}
    if abs(summary["net"]/100-mean(v["net"] for v in paired.values())) > 1e-10:
        raise ValueError("net account reconciliation failed")
    for year, reference in summary["annual"].items():
        annual = [v["history"]["annual_mean_returns"][year] for v in paired.values()]
        np.testing.assert_allclose(reference, 100*np.mean(annual, axis=0), atol=1e-9, rtol=0.)
    return dict(summary=summary, symbols=symbols, paired=paired)


def check_controls(cells, spec):
    if set(cells) != set(spec["arms"]) or any(
            set(c["paired"]) != {str(s) for s in spec["seeds"]} for c in cells.values()):
        raise ValueError("complete frozen roster required")
    if len({run["holding_sha256"] for c in cells.values() for run in c["paired"].values()}) != 1:
        raise ValueError("holding paths changed between models")
    groups = [set(c["symbols"]) for c in cells.values()]
    if any(g != groups[0] for g in groups):
        raise ValueError("stock cohort changed")
    return {s: leaders({k: c["symbols"][s] for k, c in cells.items()}) for s in sorted(groups[0])}


def audit():
    spec = protocol()
    original, carry, coverage, panels, rows = inputs(spec)
    results = {k: {} for k in panels}
    for arm, tables in scenarios(original, carry, panels, rows, spec):
        for label, panel in panels.items():
            results[label][arm] = summarize(panel, arm, tables, spec["seeds"])
        print(arm, "verified", flush=True)
    best = {k: check_controls(cells, spec) for k, cells in results.items()}
    return dict(coverage=coverage, results=results, best=best, protocol=PROTOCOL, inputs=spec,
                symbol_columns=["net", "holding", "drawdown", "holding_drawdown", "short",
                                "winning_exits", "exits"], evaluation_sha256=checksum(__file__),
                historical_membership_verified=False, training_performed=False,
                development_evaluated=False, retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    write_once(OUTPUT / "replay.json", canonical(audit()))
