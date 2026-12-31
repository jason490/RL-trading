"""Frozen no-fit observation of development models on completed 2026 sessions."""

from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
import json

from rl_stocks.core.contracts import UNIVERSE, Bar, canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.storage.immutable import load
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.latest_year_observation_spec import OUTPUT, PROTOCOL, ROOT, SNAPSHOT, protocol
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.features.registry.assemble import assemble
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.drawdown_exposure import (
    drawdown_by_session, replay_arm as replay_exposure)
from rl_stocks.training.supervised.hold_switch import replay_arm as replay_hold_switch
from rl_stocks.training.supervised.open_hold import replay_supervised
from rl_stocks.training.supervised.spy_context import (
    context_by_session, replay_arm as replay_context)

ACTION = (1.0, 1.0, 1.0, 1.0)
ARMS = ("holding", "always_long", "ridge", "learned_exposure", "spy_context", "hold_switch")


def _load_evaluation(entry):
    path = ROOT / entry["evaluation"]
    if checksum(path) != entry["sha256"]:
        raise ValueError("frozen development evaluation required")
    return json.loads(path.read_bytes())


def frozen_models(spec):
    ridge = _load_evaluation(spec["models"]["open_hold_ridge"])
    exposure = _load_evaluation(spec["models"]["drawdown_exposure"])
    context = _load_evaluation(spec["models"]["spy_context"])
    hold_switch = _load_evaluation(spec["models"]["hold_switch"])
    if (ridge["development_model"]["weights"] != exposure["development_model"]["weights"]
            or ridge["development_model"]["weights"] != context["development_model"]["weights"]
            or ridge["development_model"]["weights"] != hold_switch["development_model"]["weights"]):
        raise ValueError("matched seven-feature development ridge required")
    return {
        "ridge": ridge["development_model"],
        "direction": exposure["development_model"],
        "risk": exposure["development_risk_model"],
        "context": context["development_candidate_model"],
        "hold_switch": hold_switch["development_model"],
    }


def history(snapshot=None):
    spec = protocol()
    path = ROOT / "data/raw" / (snapshot or spec["snapshot"])
    if path.name != SNAPSHOT:
        raise ValueError("declared latest-year snapshot required")
    bars, provenance = load(path)
    if provenance["request"]["end"] != "2026-12-31":
        raise ValueError("completed sessions through 2026-12-30 required")
    by_symbol = {symbol: [bar for bar in bars if bar.symbol == symbol] for symbol in spec["symbols"]}
    if any(not series or series[0].session != spec["warmup"][0]
           or series[-1].session != spec["observation"][1]
           or any(bar.session >= "2026-12-31" for bar in series)
           for series in by_symbol.values()):
        raise ValueError("complete warmup and completed 2026 sessions required")
    sessions = [bar.session for bar in by_symbol["SPY"]]
    if any([bar.session for bar in series] != sessions for series in by_symbol.values()):
        raise ValueError("aligned latest-year sessions required")
    return by_symbol, provenance


def episodes(by_symbol, spec):
    result = {}
    for symbol, series in by_symbol.items():
        rows, names = assemble(series)
        if names != spec["features"]:
            raise ValueError("daily indicator schema required")
        selected = [row for row in rows
                    if spec["observation"][0] <= series[row["bar"]].session <= spec["observation"][1]]
        if (not selected
                or series[selected[0]["bar"]].session != spec["observation"][0]
                or series[selected[-1]["bar"]].session != spec["observation"][1]
                or any(selected[i]["bar"] != selected[i - 1]["bar"] + 1
                       for i in range(1, len(selected)))):
            raise ValueError("complete 2026 feature window required")
        result[f"{symbol}-observation-0"] = {
            "symbol": symbol,
            "split": "observation",
            "bars": [asdict(series[row["bar"]]) for row in selected],
            "features": [row["values"] for row in selected],
            "atr": [row["atr"] for row in selected],
        }
    return result


def contexts(by_symbol):
    spy = [asdict(bar) for bar in by_symbol["SPY"]]
    return {symbol: context_by_session([asdict(bar) for bar in series], spy)
            for symbol, series in by_symbol.items()}


def drawdowns(by_symbol):
    return {symbol: drawdown_by_session([asdict(bar) for bar in series])
            for symbol, series in by_symbol.items()}


def _run_record(episode, rows, events, config, mean_abs_exposure=None, switches=None):
    record = dict(symbol=episode["symbol"], metrics=metrics(rows, events, config.initial_equity),
                  directional=directional_attribution(episode, rows, events, config.initial_equity),
                  baselines=baselines(episode, config), rows=rows, events=events)
    if mean_abs_exposure is not None:
        record["mean_abs_exposure"] = mean_abs_exposure
    if switches is not None:
        record["switches"] = switches
    return record


def replay_constant(episode, action):
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**bar) for bar in episode["bars"]]
    rows = []
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return _run_record(episode, rows, sim.portfolio.events, config)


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
        excesses = [n - h for n, h in zip(nets, holds)]
        stock_excess = [100 * (r["metrics"]["net_return"] - r["baselines"]["buy_hold"]["metrics"]["net_return"])
                        for r in batch.values() if r["symbol"] not in UNIVERSE]
        stock_names = {r["symbol"] for r in batch.values()} - set(UNIVERSE)
        declines = declining_stock_summary(batch, stock_names) if stock_names else {
            "count": 0, "positive_policy_and_short_pnl_count": 0}
        exposures = [r["mean_abs_exposure"] for r in batch.values() if "mean_abs_exposure" in r]
        switches = [r["switches"] for r in batch.values() if "switches" in r]
        result[name] = dict(
            n=len(batch), net=mean(nets), holding=mean(holds), excess=mean(excesses),
            median_stock_excess=median(stock_excess) if stock_excess else None,
            drawdown=mean(draws), holding_drawdown=mean(hold_draws),
            costs=mean(r["metrics"]["costs"] for r in batch.values()),
            short=mean(100 * r["directional"]["short_return_contribution"] for r in batch.values()),
            decliners=declines["count"],
            positive_and_short=declines["positive_policy_and_short_pnl_count"],
            mean_abs_exposure=mean(exposures) if exposures else None,
            switches=mean(switches) if switches else None)
    return result


def evaluate(panel, models, context, drawdown):
    arms = {
        "holding": {k: (lambda held: dict(
            symbol=e["symbol"], metrics=held["metrics"],
            directional=dict(short_return_contribution=0., short_net_pnl=0.),
            baselines=dict(buy_hold=held), rows=held["rows"], events=[]))(
            baselines(e, open_hold_config())["buy_hold"])
                    for k, e in panel.items()},
        "always_long": {k: replay_constant(e, ACTION) for k, e in panel.items()},
        "ridge": {},
        "learned_exposure": {},
        "spy_context": {},
        "hold_switch": {},
    }
    for key, episode in panel.items():
        ridge = replay_supervised(episode, models["ridge"], development=True)
        arms["ridge"][key] = _run_record(episode, ridge["rows"], ridge["events"], ridge["config"], 1.0)
        exposure = replay_exposure(episode, models["direction"], models["risk"], drawdown,
                                   arm="candidate", development=True)
        arms["learned_exposure"][key] = _run_record(
            episode, exposure["rows"], exposure["events"], exposure["config"],
            exposure["mean_abs_exposure"])
        spy = replay_context(episode, models["context"], context, arm="candidate", development=True)
        arms["spy_context"][key] = _run_record(episode, spy["rows"], spy["events"], spy["config"], 1.0)
        switched = replay_hold_switch(episode, models["hold_switch"], arm="candidate", development=True)
        arms["hold_switch"][key] = _run_record(
            episode, switched["rows"], switched["events"], switched["config"], 1.0,
            switched["switches"])
    return {arm: dict(groups=summarize(runs),
                      symbols={r["symbol"]: dict(net=100 * r["metrics"]["net_return"],
                                                 holding=100 * r["baselines"]["buy_hold"]["metrics"]["net_return"],
                                                 drawdown=100 * r["metrics"]["max_drawdown"],
                                                 short=100 * r["directional"]["short_return_contribution"])
                               for r in runs.values()})
            for arm, runs in arms.items()}


def run(output=OUTPUT):
    spec = protocol()
    models = frozen_models(spec)
    by_symbol, provenance = history()
    panel = episodes(by_symbol, spec)
    result = dict(
        protocol=PROTOCOL, snapshot=SNAPSHOT, seed=11,
        results={"observation": evaluate(panel, models, contexts(by_symbol), drawdowns(by_symbol))},
        models=models, inputs=spec, provenance={
            "request": provenance["request"],
            "coverage": {symbol: provenance["coverage"][symbol] for symbol in spec["symbols"]},
        },
        training_performed=False, used_for_selection=False, retired_test_access=True,
        can_pass_screen=False, performance_promotion=False)
    write_once(Path(output) / "evaluation.json", canonical(result))
    return result


if __name__ == "__main__":
    run()
