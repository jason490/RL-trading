"""Decompose matched frozen daily paths without fitting or changing a request."""

from collections import defaultdict
import json
import math
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.evaluation.indicator_overlap import ROOT, SOURCES, restore
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.pnl_bridge import bridge, holding_bridge
from rl_stocks.training.supervised import horizon_spec

OUTPUT = ROOT / "results/exposure-timing-2026-12-27/diagnostic.json"


def partition(relative_shares, holding):
    """Separate a constant mean share ratio from its time variation."""
    x, h = np.asarray(relative_shares, dtype=float), np.asarray(holding, dtype=float)
    if x.ndim != 1 or not x.size or h.shape != x.shape or not np.isfinite([x, h]).all():
        raise ValueError("aligned finite exposures and holding gains required")
    ratio = float(x.mean())
    return ratio, (ratio-1)*float(h.sum()), float((x-ratio) @ h)


def flat_reason(row, events):
    if row["quantity"]:
        raise ValueError("flat close required")
    if events and events[-1]["reason"] in ("holding_limit", "stop", "target_near", "target_far"):
        return {"target_near": "target", "target_far": "target"}.get(events[-1]["reason"], events[-1]["reason"])
    return "cash" if row["raw_action"][0] == 0 else "unfilled"


def attribute(episode, run):
    cfg = SimulationConfig()
    initial = cfg.initial_equity
    rows, events = run["rows"], run["events"]
    actual = bridge(episode, rows, events, initial, training=True)
    held = holding_bridge(episode, run["baselines"]["buy_hold"], cfg, training=True)
    by_day = defaultdict(list)
    for event in events:
        by_day[event["time"][:10]].append(event)
    ratio = {"overnight": [], "day": []}
    gain = {"overnight": [], "day": []}
    causes = {reason: [0, 0.] for reason in ("cash", "holding_limit", "stop", "target", "unfilled")}
    exit_effect = defaultdict(float)
    shares = position = 0
    scale = 100/initial
    for i, (bar, row, a, b) in enumerate(zip(episode["bars"][1:], rows, actual["rows"], held["rows"], strict=True)):
        if i:
            if shares <= 0:
                raise ValueError("positive matched holding shares required")
            ratio["overnight"].append(position/shares)
            gap = b["components"]["overnight"]*scale
            gain["overnight"].append(gap)
            if not math.isclose(position/shares*gap, a["components"]["overnight"]*scale, abs_tol=1e-9):
                raise ValueError("overnight exposure mismatch")
            if not position:
                prior = rows[i-1]
                bucket = causes[flat_reason(prior, by_day[prior["session"]])]
                bucket[0] += 1
                bucket[1] -= gap
        shares = (math.trunc(shares*bar["split"]) if i else
                  int(initial/(bar["open"]*(1+(cfg.fee_bps+cfg.impact_bps)/10000))))
        position = math.trunc(position*bar["split"])
        later = False
        for event in by_day[row["session"]]:
            if event["time"] == bar["open_time"] and not later:
                position += event["delta"]
            elif event["time"] == bar["event_time"]:
                later = True
                exit_effect[event["reason"]] += event["delta"]*(bar["close"]-event["reference_price"])*scale
            else:
                raise ValueError("unexpected fill timestamp or ordering")
        ratio["day"].append(position/shares)
        gain["day"].append(shares*(bar["close"]-bar["open"])*scale)
        position = row["quantity"]
    result = {}
    for period in ratio:
        avg, level, timing = partition(ratio[period], gain[period])
        result.update({period+"_ratio": avg, period+"_level": level, period+"_timing": timing})
    result["exit_effect"] = sum(exit_effect.values())
    result["exit_stop"] = exit_effect["stop"]
    result["exit_target"] = exit_effect["target_near"] + exit_effect["target_far"]
    for name, (count, amount) in causes.items():
        result["flat_"+name] = amount
        result["nights_"+name] = count
    result["net"] = actual["net_return_pp"]
    result["holding"] = held["net_return_pp"]
    parts = {k: v-held["components_pp"][k] for k, v in actual["components_pp"].items()}
    for name in ("dividends", "fees", "impact", "borrow", "overnight"):
        result[name] = parts[name]
    result["day"] = parts["inherited_intraday"] + parts["fill_to_close"]
    result["costs"] = sum(parts[k] for k in ("fees", "impact", "borrow"))
    result["excess"] = result["net"]-result["holding"]
    result["short"] = run["directional"]["short_return_contribution"]*100
    for total, terms in (("overnight", ("overnight_level", "overnight_timing")),
                         ("day", ("day_level", "day_timing", "exit_effect")),
                         ("exit_effect", ("exit_stop", "exit_target")),
                         ("excess", ("overnight", "day", "costs", "dividends"))):
        if not math.isclose(result[total], sum(result[k] for k in terms), abs_tol=1e-8, rel_tol=0):
            raise ValueError("unreconciled attribution: "+total)
    return result


def average(records):
    return {k: mean(r[k] for r in records) for k in records[0]}


def replay(episodes, requests, reference):
    runs = {key: account(key, e, requests) for key, e in episodes.items()}
    if (len(requests) != 19136 or digest(runs) != reference["paths_sha256"]
            or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING):
        raise ValueError("changed frozen paths")
    symbols = {e["symbol"]: attribute(e, runs[k]) for k, e in episodes.items()}
    groups = dict(all=average(list(symbols.values())))
    for group, etf in (("stocks", False), ("etfs", True)):
        groups[group] = average([r for s, r in symbols.items() if (s in UNIVERSE) == etf])
    if not math.isclose(groups["all"]["net"], reference["score"]*100, abs_tol=1e-8):
        raise ValueError("published score differs")
    if "attribution" in reference:
        for name in ("overnight", "intraday", "dividends", "costs"):
            if not math.isclose(groups["all"]["day" if name == "intraday" else name],
                                reference["attribution"][name], abs_tol=1e-8):
                raise ValueError("published attribution differs")
    return groups


def audit():
    spec = horizon_spec.protocol()
    root = ROOT / "data/datasets"
    episodes = training_window(read_dataset(root/spec["dataset"]), original_panel_only=True)["episodes"]
    rows = read_dataset(root/horizon_spec.PAYLOAD)["rows"]
    panels = {y: [r[:3] for r in rows if int(r[2][:4]) == y] for y in spec["years"]}
    ids = [tuple(r) for group in panels.values() for r in group]
    results = {}
    for arm, (folder, identity, directory) in SOURCES.items():
        path = folder/"evaluation.json"
        if checksum(path) != identity:
            raise ValueError("published source changed")
        report = json.loads(path.read_bytes())
        if report["dataset"] != spec["dataset"] or not report["cleanup_verified"]:
            raise ValueError("unmatched accounts or unverified archive")
        if not results:
            results["always_long"] = replay(episodes, dict.fromkeys(ids, 1), report["constant_long"])
        for seed in spec["seeds"]:
            name = f"{arm}-{seed}"
            _, sides = restore(report, arm, directory, seed, panels)
            results[name] = replay(episodes, dict(zip(ids, sides.tolist(), strict=True)), report["cells"][name])
            print(name, "reconciled", flush=True)
        results[arm] = {group: average([results[f"{arm}-{s}"][group] for s in spec["seeds"]])
                        for group in results["always_long"]}
    return dict(cells=results, dataset=spec["dataset"], period=spec["period"], holding_sha256=HOLDING,
                evaluations={a: x[1] for a, x in SOURCES.items()}, training_performed=False,
                policy_changed=False, retired_test_access=False, development_evaluated=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
