"""Replay the registered policy trees and controls on two frozen training panels."""

import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, digest
from rl_stocks.data.generation.datasets import normalizer_from, read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.evaluation import directional_transfer, sector_diagnostics, stock_transfer
from rl_stocks.evaluation.direction import directional_attribution
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.policy_gates import gates
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.policy_trees import predict
from rl_stocks.runtime.colab.policy_trees import verify
from rl_stocks.training.supervised import policy_trees_spec as study
from rl_stocks.training.supervised.carry_data import FIELDS
from rl_stocks.training.supervised.policy_trees_data import cycle, folds
from rl_stocks.training.supervised.policy_trees_runner import check_record

RIDGE = "3ee8e64c21349dedcd7cc69387d8bebecf9125c6f1c8347a2a8ba49c47dd9cdd"


def reference(spec):
    """Reuse all three verified ridge runs. No model selection or new prediction."""
    path = sector_diagnostics.OUTPUT / "breadth.json"
    if checksum(path) != RIDGE or checksum(directional_transfer.OUTPUT) != spec["reference"]:
        raise ValueError("verified separated ridge reference required")
    scores = json.loads(path.read_bytes())
    previous = json.loads(directional_transfer.OUTPUT.read_bytes())
    if (scores["dates"] != spec["period"] or scores["dataset"] != spec["dataset"]
            or scores["seeds"] != spec["seeds"] or scores["retired_test_access"]):
        raise ValueError("incompatible ridge benchmark")
    holdings = set()
    for seed in spec["seeds"]:
        name = f"directional-separated-{seed}"
        paths = previous["cells"][name]
        if scores["sources"][name] != [paths["original_paths_sha256"], paths["paths_sha256"]]:
            raise ValueError("reference paths changed")
        holdings.add(paths["holding_sha256"])
    if len(holdings) != 1:
        raise ValueError("holding replay changed")
    return scores, holdings.pop()


def accounts(episode, key, actions, config):
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    rows = []
    for start in range(0, len(bars)-1, config.max_holding):
        identity = key, bars[start].available_time, bars[start+1].available_time
        steps = min(len(bars)-1-start, config.max_holding)
        cycle(sim, bars, episode["atr"], start, steps, actions[identity], trace=rows)
    fills = sim.portfolio.events
    return dict(symbol=episode["symbol"], rows=rows, events=fills, metrics=metrics(rows, fills),
                directional=directional_attribution(episode, rows, fills),
                baselines=baselines(episode, config))


def forecast(payload, folder, transfer, spec):
    tables = {s: {"policy": {}, "roots": {}} for s in spec["seeds"]}
    audit = {}
    for name, meta, _, (xp, y), _ in folds(payload):
        year = str(meta["year"])
        record = json.loads((folder / (name+".json")).read_bytes())
        ids = [tuple(r[:3]) for r in payload["rows"] if r[2][:4] == year]
        if digest(ids) != meta["keys_sha256"]:
            raise ValueError("changed forecast order")
        scores = check_record(record, meta, xp)
        norm = normalizer_from(meta["normalizer"])
        times = {r[1:] for r in ids}
        extra = [(k, norm.transform(v, FIELDS)) for k, v in transfer[year] if k[1:] in times]
        if len(extra) != len(times)*85:
            raise ValueError("missing transfer inputs")
        extra_ids, extra_x = zip(*extra, strict=True)
        combined_ids = [*ids, *extra_ids]
        stats = dict(training_rows=meta["training_rows"], testable_rows=len(y),
                     anchors=len(times), splits=sum("column" in t for t in record["trees"]))
        for arm, table in tables[meta["seed"]].items():
            original = scores if arm == "policy" else predict(record["trees"], xp, len(FIELDS), roots=True)
            out = predict(record["trees"], extra_x, len(FIELDS), roots=arm == "roots")
            chosen = np.vstack((original, out)).argmax(axis=1)
            stats[arm] = dict(mse=float(np.mean((original[:len(y)]-y)**2)),
                              mean_selected_log_payoff=float(y[np.arange(len(y)), chosen[:len(y)]].mean()),
                              fitted_universe_counts=np.bincount(chosen[:len(ids)], minlength=len(y[0])).tolist(),
                              transfer_counts=np.bincount(chosen[len(ids):], minlength=len(y[0])).tolist())
            for identity, index in zip(combined_ids, chosen, strict=True):
                if identity in table:
                    raise ValueError("duplicate anchor forecast")
                table[identity] = payload["actions"][index]
        audit[name] = stats
    return tables, audit


def path(runs, dates, *, holding=False):
    daily = []
    for run in runs.values():
        rows = (run["baselines"]["buy_hold"] if holding else run)["rows"]
        if [r["session"] for r in rows] != dates:
            raise ValueError("mismatched trading dates")
        daily.append([r["equity"] for r in rows])
    return np.diff(np.asarray(daily).mean(axis=0), prepend=100000.) / 100000.


def summarize(runs):
    result = stock_transfer.describe(runs)
    counts = [sector_diagnostics.execution(r) for r in runs.values()]
    result["execution"] = {k: mean(r[k] for r in counts) for k in counts[0]}
    for name, observed in (("risk", list(runs.values())),
                           ("holding_risk", [r["baselines"]["buy_hold"] for r in runs.values()])):
        result[name] = {k: mean(r["metrics"][k] for r in observed)
                        for k in ("volatility", "sharpe", "turnover", "costs")}
        result[name].update(annualization_sessions=252, risk_free_rate=0.)
    return result


def replay(panel, actions, dates, config, expected):
    if actions is None:
        sides = {(k, a["available_time"], b["available_time"]): 1 for k, e in panel.items()
                 for a, b in zip(e["bars"], e["bars"][1:])}
        runs = {k: account(k, e, sides) for k, e in panel.items()}
    else:
        runs = {k: accounts(e, k, actions, config) for k, e in panel.items()}
    if digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != expected:
        raise ValueError("matched holding changed")
    groups = {}
    for run_id, run in runs.items():
        group = "transfer" if len(panel) == 85 else "etfs" if run["symbol"] in UNIVERSE else "original"
        groups.setdefault(group, {})[run_id] = run
    return {g: (summarize(r), path(r, dates), path(r, dates, holding=True))
            for g, r in groups.items()}


def evaluate(data, payload, folder):
    spec = study.protocol()
    config = SimulationConfig(**spec["simulation"])
    if config != SimulationConfig():
        raise ValueError("simulator defaults changed")
    benchmark, holding = reference(spec)
    original, extra = stock_transfer.panels(data)
    bars = next(iter(original.values()))["bars"]
    dates = [b["session"] for b in bars[1:]]
    if [dates[0], dates[-1]] != spec["period"] or len(dates) != 736:
        raise ValueError("registered evaluation interval required")
    carry = read_dataset(study.ROOT / "data/datasets" / spec["input_features"])
    windows, transfer = stock_transfer.transfer_rows(extra, bars, stock_transfer.context(carry["rows"], original))
    tables, diagnostics = forecast(payload, folder, transfer, spec)
    del carry, transfer, extra
    results = {s: {} for s in spec["seeds"]}
    daily = {s: {} for s in spec["seeds"]}
    constants = {}
    for panel, identity in ((original, HOLDING), (windows, holding)):
        for group, (stats, long, held) in replay(panel, None, dates, config, identity).items():
            ref = benchmark["summary"][group]["directional-separated"]
            if (sorted(stats["symbols"]) != sorted(benchmark["membership"][group])
                    or abs(stats["holding"] - ref["holding"]/100) > 1e-10):
                raise ValueError("reference universe or holding discrepancy")
            constants[group] = dict(long=stats, ridge_net=[r/100 for r in ref["seed_net"]],
                                    ridge_drawdown=[r/100 for r in ref["seed_drawdown"]])
            for s in spec["seeds"]:
                daily[s][group] = dict(holding=held, long=long)
        for seed, arms in tables.items():
            for arm, actions in arms.items():
                for g, (stats, contributions, held) in replay(panel, actions, dates, config, identity).items():
                    results[seed].setdefault(g, {})[arm] = stats
                    daily[seed][g][arm] = contributions
                print(len(panel), seed, arm, "verified", flush=True)
    verdict = gates(dates, results, daily, spec)
    return dict(gates=verdict, passed=verdict["passed"], results=results, controls=constants,
                forecasts=diagnostics, period=spec["period"], seeds=spec["seeds"], ridge_sha256=RIDGE,
                actions=payload["actions"], symbol_columns=["net", "holding", "drawdown",
                    "holding_drawdown", "short", "winning_exits", "exits"],
                development_evaluated=False, retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="policy_trees",
                     description=__doc__)
