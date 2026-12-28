"""Check one-session risk labels against the frozen continuous accounts."""

from copy import copy
import json
import math

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation import directional_choice as choice
from rl_stocks.evaluation import shared_risk
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.evaluation.directional_transfer import REFERENCE
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import session_trees_spec as study
from rl_stocks.training.supervised.session_risk_data import validate

OUTPUT = shared_risk.ROOT / "inherited-risk.json"


def opening(sim, bar, liquidate=False):
    """Mark before opening fills, or liquidate a separate copy after gap protection."""
    branch = copy(sim)
    branch.portfolio = copy(sim.portfolio)
    branch.portfolio.events = []
    branch.portfolio.corporate_action(bar)
    if liquidate:
        if bar.split != 1 and branch.protection:
            branch.protection = tuple(v/bar.split for v in branch.protection)
        branch.protect(bar, gap_only=True)
        branch.trade(0, bar.open, bar.open_time, "exit_open")
    return branch.portfolio.equity(bar.open)


def windows(key, episode, sides, run):
    bars = [Bar(**b) for b in episode["bars"]]
    sim = Simulator()
    initial = sim.config.initial_equity
    total = 0.
    results = {}
    if episode["split"] != "train" or bars[-1].session > "2020-12-02":
        raise ValueError("training-only windows required")
    for i, (before, entry, expected) in enumerate(zip(bars[:-1], bars[1:], run["rows"], strict=True)):
        identity = (key, before.available_time, entry.available_time)
        side = sides[identity]
        if side not in (-1, 1):
            raise ValueError("directional request required")
        inherited = sim.portfolio.quantity*side
        capital = opening(sim, entry)
        row = sim.advance([side, 1., 1., 1.], before, entry, episode["atr"][i])
        row["session"] = entry.session
        if row != expected or not math.isfinite(capital) or capital <= 0:
            raise ValueError("continuous account mismatch")
        if i+2 == len(bars):
            total += row["equity"]-capital
            break
        exit_bar = bars[i+2]
        mark = opening(sim, exit_bar)
        settled = opening(sim, exit_bar, liquidate=True)
        total += mark-capital
        state = "flat" if not inherited else "same" if inherited > 0 else "reverse"
        results[identity] = (side, state, mark/capital-1, settled/capital-1, exit_bar.available_time)
    if (not math.isclose(total, run["rows"][-1]["equity"]-initial, abs_tol=1e-6, rel_tol=0)
            or sim.portfolio.events != run["events"]):
        raise ValueError("lost cash flows or changed fills")
    return results


def forecasts(report, rows, seed):
    path = study.ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/session_trees"
    aligned = {}
    for year in study.protocol()["years"]:
        batch = [r for r in rows if int(r[2][:4]) == year]
        for arm in study.protocol()["arms"]:
            file = path/f"{year}-{arm}-{seed}.json"
            if checksum(file) != report["model_files"][file.name]:
                raise ValueError("changed tree archive")
            record = json.loads(file.read_bytes())
            if digest([r[:4] for r in batch]) != record["metadata"]["keys_sha256"]:
                raise ValueError("changed decision order")
            for r, p in zip(batch, record["predictions"], strict=True):
                key = tuple(r[:3])
                cell = aligned.setdefault(key, dict(release=r[3], flat=r[5], prior=record["metadata"]["prior"]))
                if arm in cell or cell["prior"] != record["metadata"]["prior"]:
                    raise ValueError("unmatched training rates")
                cell[arm] = p
    return aligned


def summarize(data):
    """Each row contains flat, marked and liquidated events plus three probabilities."""
    x = np.asarray(data, dtype=float)
    if not len(x):
        return dict(count=0)
    if (x.ndim != 2 or x.shape[1] != 6 or not np.isin(x[:, :3], [0, 1]).all()
            or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1):
        raise ValueError("complete binary events and forecasts required")
    flat, marked, closed = x[:, :3].T
    rates = {k: float(c.mean()) for k, c in zip(("flat", "marked", "liquidated"), (flat, marked, closed))}
    scores = {}
    for k, p in zip(("history", "volatility", "separated"), x[:, 3:].T, strict=True):
        scores[k] = {"predicted": float(p.mean())}
        for j, name in enumerate(rates):
            scores[k][name] = float(np.square(p-x[:, j]).mean())
    return dict(count=len(x), rates=rates, scores=scores, flat_only=int(((flat == 1) & (marked == 0)).sum()),
                marked_only=int(((flat == 0) & (marked == 1)).sum()), marked_events=int(marked.sum()),
                inventory_flips=int((flat != closed).sum()), liquidation_flips=int((closed != marked).sum()))


def compare(episodes, table, ref, probes):
    sides = requests(episodes, table)
    runs = {k: account(k, e, sides) for k, e in episodes.items()}
    if (digest(runs) != ref["paths_sha256"]
            or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING):
        raise ValueError("published directional paths required")
    groups = {k: [] for k in ("all", "stocks", "etfs", "long", "short", "same", "reverse", "flat", "march", "other")}
    loss = study.protocol()["loss"]
    for k, episode in episodes.items():
        panel = "etfs" if episode["symbol"] in UNIVERSE else "stocks"
        for identity, (side, state, mark, settled, release) in windows(k, episode, sides, runs[k]).items():
            row = probes[identity]
            if row["release"] != release:
                raise ValueError("wrong risk horizon")
            j = int(side > 0)
            values = [row["flat"][j], int(mark <= -loss), int(settled <= -loss),
                      row["prior"][j], row["volatility"][j], row["separated"][j]]
            month = "march" if "2020-03" in (identity[2][:7], release[:7]) else "other"
            for group in ("all", panel, "long" if side > 0 else "short", state, month):
                groups[group].append(values)
    if len(groups["all"]) != len(probes) or len(probes) != 735*26:
        raise ValueError("incomplete training-only windows")
    return groups


def audit():
    risk = shared_risk.ROOT/"evaluation.json"
    carry = choice.STUDY/"evaluation.json"
    if any(checksum(p) != sha for p, sha in ((choice.OUTPUT, REFERENCE), (carry, choice.EVALUATION),
                                             (risk, shared_risk.IDENTITY))):
        raise ValueError("verified reports required")
    policy, report = [json.loads(p.read_bytes()) for p in (choice.OUTPUT, risk)]
    root = study.ROOT/"data/datasets"
    spec = study.protocol()
    episodes = training_window(read_dataset(root/spec["dataset"]), original_panel_only=True)["episodes"]
    tables = choice.restore(json.loads(carry.read_bytes()), read_dataset(root/choice.PAYLOAD))
    rows = validate(read_dataset(root/study.PAYLOAD))["rows"]
    cells, pooled = {}, {}
    for seed in spec["seeds"]:
        predictions = forecasts(report, rows, seed)
        for arm in choice.protocol()["arms"]:
            name = f"{arm}-{seed}"
            groups = compare(episodes, tables[name][1], policy["cells"][name], predictions)
            cells[name] = {k: summarize(v) for k, v in groups.items()}
            for k, v in groups.items():
                pooled.setdefault(arm, {}).setdefault(k, []).extend(v)
            print(name, "matched", flush=True)
    return dict(cells=cells, pooled={a: {k: summarize(v) for k, v in g.items()} for a, g in pooled.items()},
                dataset=spec["dataset"], risk=shared_risk.IDENTITY, policy=REFERENCE, training_performed=False,
                performance_promotion=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
