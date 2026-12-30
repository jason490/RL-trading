"""Explain frozen payoff-model and constant-long gaps without changing execution."""

from collections import Counter
import json
from math import isclose
from statistics import mean

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.evaluation.payoff_distribution import final_direction
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.pnl_bridge import bridge, holding_bridge, overnight_partition
from rl_stocks.training.supervised.distribution_spec import ROOT, protocol
from rl_stocks.training.supervised.payoff_spec import HORIZON

STUDY = ROOT / "results/payoff-distribution-2026-12-24"
EVALUATION = "79dce90ec6dd75cadfce3d91abf41bc0c9e6c546c1969b29eb75a5722fb8a29f"


def requests(episodes, models):
    """Independently regenerate requests from features and frozen year-specific weights."""
    result = {}
    for key, episode in episodes.items():
        bars = episode["bars"]
        for i, (before, after) in enumerate(zip(bars, bars[1:])):
            if i % HORIZON == 0:
                year = int(after["session"][:4])
                side = 1 if models is None else final_direction(models[year], episode["features"][i])
            result[key, before["available_time"], after["available_time"]] = side
    return result


def classify(components):
    return dict(overnight=components["overnight"],
                intraday=components["inherited_intraday"] + components["fill_to_close"],
                dividends=components["dividends"],
                costs=components["fees"] + components["impact"] + components["borrow"])


def reconcile(episode, run, *, start_offset=0):
    cfg = SimulationConfig()
    actual = bridge(episode, run["rows"], run["events"], cfg.initial_equity, training=True, start_offset=start_offset)
    holding = holding_bridge(episode, run["baselines"]["buy_hold"], cfg, training=True, start_offset=start_offset)
    partition = overnight_partition(actual, holding, run["events"], cfg.initial_equity)
    parts = classify({k: v - holding["components_pp"][k] for k, v in actual["components_pp"].items()})
    excess = actual["net_return_pp"] - holding["net_return_pp"]
    if not isclose(sum(parts.values()), excess, abs_tol=1e-8):
        raise ValueError("total gap mismatch")
    events = Counter(e["reason"] for e in run["events"])
    years = {}
    for year in protocol()["years"]:
        pairs = [(a, b) for a, b in zip(actual["rows"], holding["rows"], strict=True)
                 if a["session"].startswith(str(year))]
        years[str(year)] = sum(a["equity_change"] - b["equity_change"] for a, b in pairs) * 100 / cfg.initial_equity
    if not isclose(sum(years.values()), excess, abs_tol=1e-8):
        raise ValueError("annual gap mismatch")
    return dict(net=actual["net_return_pp"], holding=holding["net_return_pp"], excess=excess, **parts,
                **{"overnight_" + k.replace("/", "_"): v["excess_pp"] for k, v in partition.items()},
                **{"year_" + k: v for k, v in years.items()},
                **{"count_" + k: events[k] for k in ("holding_limit", "stop", "target_near", "target_far")},
                sessions=len(actual["rows"]), max_error=max(actual["max_session_error"], holding["max_session_error"]))


def aggregate(rows):
    keys = rows[0].keys()
    if any(r.keys() != keys for r in rows):
        raise ValueError("aligned component names required")
    return {k: (max if k == "max_error" else mean)(r[k] for r in rows) for k in keys}


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("original payoff distribution report required")
    report = json.loads(source.read_bytes())
    directory = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/distribution"
    dataset = protocol()["dataset"]
    episodes = training_window(read_dataset(ROOT / "data/datasets" / dataset), original_panel_only=True)["episodes"]
    arms = {}
    for name in ("constant_long", *(f"daily-{seed}" for seed in protocol()["seeds"])):
        models = None
        reference = report["constant_long"]
        if name != "constant_long":
            reference = report["cells"][name]
            models = {}
            for year in protocol()["years"]:
                path = directory / f"{year}-{name}.json"
                if checksum(path) != report["model_files"][path.name]:
                    raise ValueError("accepted model changed")
                models[year] = json.loads(path.read_bytes())
        sides = requests(episodes, models)
        runs = {k: account(k, e, sides) for k, e in episodes.items()}
        if (len(sides) != 19136 or digest(runs) != reference["paths_sha256"]
                or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING):
            raise ValueError("frozen account or holding paths changed")
        by_symbol = {e["symbol"]: reconcile(e, runs[k]) for k, e in episodes.items()}
        groups = {"all": aggregate(list(by_symbol.values()))}
        for group, etf in (("stock", False), ("etf", True)):
            groups[group] = aggregate([v for s, v in by_symbol.items() if (s in UNIVERSE) == etf])
        arms[name] = dict(groups=groups, paths_sha256=digest(runs),
                          symbol_excess_pp={s: r["excess"] for s, r in by_symbol.items()})
    return dict(dataset=dataset, evaluation_sha256=EVALUATION, holding_sha256=HOLDING,
                unit="percentage points of initial capital except counts, sessions and max_error in dollars",
                training_performed=False, development_evaluated=False, retired_test_access=False, arms=arms)


if __name__ == "__main__":
    result = audit()
    write_once(STUDY / "exposure-attribution.json", (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(result["arms"]["constant_long"]["groups"]["all"])
