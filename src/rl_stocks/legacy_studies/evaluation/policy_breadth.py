"""Audit frozen policy trees on the identical 111-instrument sector comparison."""

from collections import defaultdict
import json
from statistics import mean

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation import policy_trees as study, sector_breadth as breadth
from rl_stocks.evaluation import sector_diagnostics, stock_transfer
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import policy_trees_spec as spec

OUTPUT = spec.ROOT / "results/policy-trees-2026-12-30"
EVALUATION = "93d9f42ead39b5aabb46bb44e6264e35bec6d515e9c9ed8a65cd94f256bcd428"


def source():
    path = OUTPUT / "evaluation.json"
    if checksum(path) != EVALUATION:
        raise ValueError("reviewed policy tree results required")
    result = json.loads(path.read_bytes())
    if (result["protocol_sha256"] != spec.PROTOCOL or not result["cleanup_verified"]
            or result["retired_test_access"] or result["development_evaluated"]):
        raise ValueError("training-window policy reports required")
    return result


def check_run(row, expected):
    values = [row[k] for k in ("net", "holding", "drawdown", "holding_drawdown", "short")]
    np.testing.assert_allclose(values, np.array(expected[:5])*100, atol=1e-9, rtol=0)


def audit():
    report = source()
    protocol = spec.protocol()
    base, _ = study.reference(protocol)
    root = spec.ROOT / "data/datasets"
    original, extra = stock_transfer.panels(read_dataset(root / protocol["dataset"]))
    bars = next(iter(original.values()))["bars"]
    dates = [b["session"] for b in bars[1:]]
    carry = read_dataset(root / protocol["input_features"])
    windows, fields = stock_transfer.transfer_rows(extra, bars, stock_transfer.context(carry["rows"], original))
    folder = spec.ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/policy_trees"
    if {p.name: checksum(p) for p in folder.glob("*.json")} != report["model_files"]:
        raise ValueError("model checksum mismatch")
    tables, diagnostics = study.forecast(read_dataset(root / spec.PAYLOAD), folder, fields, protocol)
    if diagnostics != report["forecasts"]:
        raise ValueError("policy forecasts changed")
    config = SimulationConfig(**protocol["simulation"])
    observations = defaultdict(list)
    changes = defaultdict(list)
    for seed in protocol["seeds"]:
        for key, episode in {**original, **windows}.items():
            run = study.accounts(episode, key, tables[seed]["policy"], config)
            symbol = run["symbol"]
            group, = [p for p in breadth.PANELS if symbol in base["membership"][p]]
            stats, daily = sector_diagnostics.returns(run, dates)
            check_run(stats, report["results"][str(seed)][group]["policy"]["symbols"][symbol])
            observations[symbol].append(stats)
            changes[symbol].append(daily)
    daily = {k: np.mean(v, axis=0) for k, v in changes.items()}
    summary = {}
    for group, keys in base["membership"].items():
        row = breadth.summarize({s: observations[s] for s in keys}, daily, dates)
        if group in ("original", "transfer"):
            row["without_sector"] = breadth.omitted(
                {s: mean(r["excess"] for r in observations[s]) for s in keys},
                {s: next(g for g, v in base["membership"].items()
                         if g.startswith(group+"/") and s in v) for s in keys})
        if abs(row["holding"] - base["summary"][group]["directional-separated"]["holding"]) > 1e-9:
            raise ValueError("unmatched sector controls")
        if group in breadth.PANELS:
            tested = report["gates"]["seed_mean"]["groups"][group]
            if (tested["ahead_all"] != row["ahead_all"] or tested["ahead"] != row["ahead"]
                    or abs(row["without_best_month"]-100*tested["comparisons"]["holding"]["without_month"]) > 1e-8):
                raise ValueError("published checks changed")
        summary[group] = row
    return dict(evaluation=EVALUATION, matched=study.RIDGE, protocol=spec.PROTOCOL, summary=summary,
                retrospective=True, training_performed=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(OUTPUT / "breadth.json", (json.dumps(audit(), sort_keys=True, allow_nan=False)+"\n").encode())
