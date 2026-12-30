"""No-fit execution-gap replay of always-long against matched holding."""

from collections import Counter
from statistics import mean
import json

from rl_stocks.core.contracts import UNIVERSE, Bar, canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.diagnostic import ExecutionGapSimulator, diagnostic_config
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_spec import ROOT

PROTOCOL = "245fe4e426132dbf413a6f23b2dfcc147fc451ab6bb0a67ba41f19f3775f22a3"
OUTPUT = ROOT / "results/execution-gap-2026-12-30"
ACTION = (1.0, 1.0, 1.0, 1.0)


def protocol():
    path = ROOT / "configs/experiments/execution_gap.json"
    if PROTOCOL is None or checksum(path) != PROTOCOL:
        raise ValueError("fixed execution-gap protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or tuple(spec["action"]) != ACTION or spec["arms"][0] != "holding"):
        raise ValueError("declared always-long execution-gap contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec


def panels(data, spec):
    train = training_window(data, original_panel_only=True)["episodes"]
    expected = set(data["manifest"]["evaluation_symbols"])
    development = {}
    for key, episode in data["episodes"].items():
        if episode["split"] != "validation" or episode["symbol"] not in expected:
            continue
        bars = episode["bars"]
        if (bars[0]["session"] != spec["development"][0] or bars[-1]["session"] != spec["development"][1]
                or any(b["session"] >= "2024-01-01" for b in bars)):
            raise ValueError("declared development window required")
        development[key] = episode
    if set(e["symbol"] for e in train.values()) != expected or set(e["symbol"] for e in development.values()) != expected:
        raise ValueError("original 26-symbol panel required")
    if [next(iter(train.values()))["bars"][1]["session"], next(iter(train.values()))["bars"][-1]["session"]] != spec["training"]:
        raise ValueError("declared training window required")
    return {"training": train, "development": development}


def config_for(arm):
    if arm == "current":
        return diagnostic_config()
    if arm == "no_holding_limit":
        return diagnostic_config(holding_limit=False)
    if arm == "no_target_zones":
        return diagnostic_config(target_zones=False)
    if arm == "neither":
        return diagnostic_config(holding_limit=False, target_zones=False)
    raise ValueError("declared diagnostic arm required")


def replay(episode, config):
    sim = ExecutionGapSimulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    rows = []
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        row = sim.advance(ACTION, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    events = sim.portfolio.events
    return dict(symbol=episode["symbol"], metrics=metrics(rows, events),
                directional=directional_attribution(episode, rows, events),
                baselines=baselines(episode, config), rows=rows, events=events)


def symbol_record(run):
    fills = Counter(e["reason"] for e in run["events"])
    return dict(
        symbol=run["symbol"],
        net=100 * run["metrics"]["net_return"],
        holding=100 * run["baselines"]["buy_hold"]["metrics"]["net_return"],
        drawdown=100 * run["metrics"]["max_drawdown"],
        holding_drawdown=100 * run["baselines"]["buy_hold"]["metrics"]["max_drawdown"],
        costs=run["metrics"]["costs"],
        short=100 * run["directional"]["short_return_contribution"],
        flat_sessions=sum(row.get("quantity", 1) == 0 for row in run["rows"]),
        holding_limit=fills["holding_limit"],
        target_near=fills["target_near"],
        target_far=fills["target_far"],
        stops=fills["stop"])


def summarize(runs):
    groups = {
        "stocks": {k: r for k, r in runs.items() if r["symbol"] not in UNIVERSE},
        "etfs": {k: r for k, r in runs.items() if r["symbol"] in UNIVERSE},
        "all": runs,
    }
    result = {}
    for name, batch in groups.items():
        nets = [100 * r["metrics"]["net_return"] for r in batch.values()]
        holds = [100 * r["baselines"]["buy_hold"]["metrics"]["net_return"] for r in batch.values()]
        draws = [100 * r["metrics"]["max_drawdown"] for r in batch.values()]
        hold_draws = [100 * r["baselines"]["buy_hold"]["metrics"]["max_drawdown"] for r in batch.values()]
        fills = Counter(e["reason"] for r in batch.values() for e in r["events"])
        flats = [sum(row.get("quantity", 1) == 0 for row in r["rows"]) for r in batch.values()]
        shorts = [100 * r["directional"]["short_return_contribution"] for r in batch.values()]
        costs = [r["metrics"]["costs"] for r in batch.values()]
        symbols = {r["symbol"] for r in batch.values()}
        stock_names = symbols - set(UNIVERSE)
        declines = declining_stock_summary(batch, stock_names) if stock_names else {
            "count": 0, "positive_policy_and_short_pnl_count": 0}
        result[name] = dict(
            n=len(batch), net=mean(nets), holding=mean(holds), excess=mean(nets) - mean(holds),
            drawdown=mean(draws), holding_drawdown=mean(hold_draws),
            costs=mean(costs), short=mean(shorts), flat_sessions=mean(flats),
            holding_limit=fills["holding_limit"] / len(batch),
            target_near=fills["target_near"] / len(batch),
            target_far=fills["target_far"] / len(batch),
            stops=fills["stop"] / len(batch),
            decliners=declines["count"],
            positive_and_short=declines["positive_policy_and_short_pnl_count"])
    return result


def decide(results, spec):
    current = results["training"]["current"]["groups"]
    holding = current["all"]["holding"]
    matched = all(
        abs(current[group]["net"] - current[group]["holding"]) <= spec["match_tolerance_pp"]
        and current[group]["drawdown"] >= current[group]["holding_drawdown"] - spec["match_tolerance_pp"]
        for group in ("stocks", "etfs"))
    deficit = holding - current["all"]["net"]
    recovered = {}
    for arm in ("no_holding_limit", "no_target_zones", "neither"):
        recovered[arm] = (results["training"][arm]["groups"]["all"]["net"] - current["all"]["net"]) / deficit if deficit else 0.
    mainly = (not matched) and any(value >= spec["gap_share"] for value in recovered.values())
    if matched:
        next_study = "sector-regime-composites"
    elif mainly:
        next_study = "versioned-simulation-contract"
    else:
        next_study = "close-without-extension"
    return dict(matched_holding=matched, deficit=deficit, recovered=recovered,
                mainly_execution_constraints=mainly, next_study=next_study,
                development_used_for_decision=False)


def holding_runs(episodes):
    runs = {}
    for key, episode in episodes.items():
        held = baselines(episode, SimulationConfig())["buy_hold"]
        runs[key] = dict(symbol=episode["symbol"], metrics=held["metrics"],
                         directional=dict(short_return_contribution=0., short_net_pnl=0.),
                         baselines=dict(buy_hold=held), rows=held["rows"], events=[])
    return runs


def audit():
    spec = protocol()
    data = read_dataset(ROOT / "data/datasets" / spec["dataset"])
    windows = panels(data, spec)
    results = {period: {} for period in windows}
    for period, episodes in windows.items():
        held = holding_runs(episodes)
        results[period]["holding"] = dict(
            groups=summarize(held),
            symbols={run["symbol"]: symbol_record(run) for run in held.values()})
        for arm in spec["arms"][1:]:
            runs = {k: replay(e, config_for(arm)) for k, e in episodes.items()}
            if any(runs[k]["baselines"]["buy_hold"]["metrics"] != held[k]["metrics"] for k in held):
                raise ValueError("matched holding path changed")
            results[period][arm] = dict(
                groups=summarize(runs),
                symbols={run["symbol"]: symbol_record(run) for run in runs.values()})
        print(period, "verified", flush=True)
    return dict(protocol=PROTOCOL, results=results, decision=decide(results, spec), inputs=spec,
                training_performed=False, development_evaluated=True,
                retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    write_once(OUTPUT / "replay.json", canonical(audit()))
