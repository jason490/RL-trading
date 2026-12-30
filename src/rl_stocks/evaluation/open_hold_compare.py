"""Matched supervised and PPO comparison under the open-hold contract."""

from pathlib import Path
from statistics import mean, median
import json

from rl_stocks.core.contracts import UNIVERSE, Bar, canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import normalizer_from, read_dataset
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.environment.trading.env import TradingEnv
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.open_hold_ppo import CHECKPOINTS, train
from rl_stocks.training.supervised.carry_spec import ROOT
from rl_stocks.training.supervised.open_hold import (
    annual_models, development_model, original_episodes, replay_supervised)

PROTOCOL = "35e9c6c61f69460fdf8e66e06310496296ba41b8cfd74f91a865dd2259e543dc"
OUTPUT = ROOT / "results/open-hold-compare-2026-12-30"
ACTION = (1.0, 1.0, 1.0, 1.0)


def protocol():
    path = ROOT / "configs/experiments/open_hold_compare.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed open-hold comparison protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["rl"]["steps"] != 49152 or spec["rl"]["seed_screen"] != 11):
        raise ValueError("declared open-hold comparison contract required")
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
    return {"training": train, "development": development}


def _run_record(episode, rows, events, config):
    return dict(symbol=episode["symbol"], metrics=metrics(rows, events, config.initial_equity),
                directional=directional_attribution(episode, rows, events, config.initial_equity),
                baselines=baselines(episode, config), rows=rows, events=events)


def replay_constant(episode, action):
    config = open_hold_config()
    sim = Simulator(config)
    bars = [Bar(**b) for b in episode["bars"]]
    rows = []
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        row = sim.advance(action, before, after, episode["atr"][i])
        row["session"] = after.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    return _run_record(episode, rows, sim.portfolio.events, config)


def replay_ppo(episode, model, data):
    config = open_hold_config()
    env = TradingEnv([episode], normalizer_from(data["normalizer"]), data["names"], config)
    obs, _ = env.reset(seed=11, options={"episode": 0})
    rows = []
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        info = dict(info)
        info.pop("events", None)
        rows.append(info)
        if terminated or truncated:
            break
    return _run_record(episode, rows, env.sim.portfolio.events, config)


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
        result[name] = dict(
            n=len(batch), net=mean(nets), holding=mean(holds), excess=mean(excesses),
            median_stock_excess=median(stock_excess) if stock_excess else None,
            drawdown=mean(draws), holding_drawdown=mean(hold_draws),
            costs=mean(r["metrics"]["costs"] for r in batch.values()),
            short=mean(100 * r["directional"]["short_return_contribution"] for r in batch.values()),
            decliners=declines["count"],
            positive_and_short=declines["positive_policy_and_short_pnl_count"])
    return result


def passes(groups, gates):
    stocks, etfs = groups["stocks"], groups["etfs"]
    return (stocks["excess"] >= gates["minimum_stock_excess_pp"]
            and etfs["excess"] >= gates["minimum_etf_excess_pp"]
            and stocks["median_stock_excess"] >= gates["minimum_median_stock_excess_pp"]
            and stocks["drawdown"] >= stocks["holding_drawdown"] - gates["maximum_drawdown_gap_pp"]
            and etfs["drawdown"] >= etfs["holding_drawdown"] - gates["maximum_drawdown_gap_pp"])


def evaluate_period(episodes, data, models, ppo_models, *, development=False):
    arms = {
        "holding": {k: (lambda held: dict(
            symbol=e["symbol"], metrics=held["metrics"],
            directional=dict(short_return_contribution=0., short_net_pnl=0.),
            baselines=dict(buy_hold=held), rows=held["rows"], events=[]))(
            baselines(e, open_hold_config())["buy_hold"])
                    for k, e in episodes.items()},
        "always_long": {k: replay_constant(e, ACTION) for k, e in episodes.items()},
        "supervised": {k: _run_record(e, *(lambda rec: (rec["rows"], rec["events"]))(
            replay_supervised(e, models, development=development)), open_hold_config())
                       for k, e in episodes.items()},
    }
    for label, model in ppo_models.items():
        arms[label] = {k: replay_ppo(e, model, data) for k, e in episodes.items()}
    return {arm: dict(groups=summarize(runs),
                      symbols={r["symbol"]: dict(net=100 * r["metrics"]["net_return"],
                                                 holding=100 * r["baselines"]["buy_hold"]["metrics"]["net_return"],
                                                 drawdown=100 * r["metrics"]["max_drawdown"],
                                                 short=100 * r["directional"]["short_return_contribution"])
                               for r in runs.values()})
            for arm, runs in arms.items()}


def select_checkpoint(training_scores):
    best = None
    chosen = None
    for steps in CHECKPOINTS:
        score = training_scores[steps]
        if best is None or score > best:
            best, chosen = score, steps
    return chosen


def run(output=OUTPUT, *, seed=11):
    spec = protocol()
    data = read_dataset(ROOT / "data/datasets" / spec["dataset"])
    windows = panels(data, spec)
    train_eps = original_episodes(data, "train")
    models = annual_models(train_eps)
    dev_model = development_model(train_eps)
    saved = train(data, ROOT / "artifacts/open-hold-compare" / f"seed-{seed}", seed=seed)
    from stable_baselines3 import PPO
    loaded = {steps: PPO.load(path, device="cpu") for steps, path in saved.items()}
    training_scores = {}
    checkpoint_training = {}
    for steps, model in loaded.items():
        cell = evaluate_period(windows["training"], data, models, {f"ppo_{steps}": model})
        training_scores[steps] = cell[f"ppo_{steps}"]["groups"]["all"]["net"]
        checkpoint_training[steps] = cell
        print("eval", steps, training_scores[steps], flush=True)
    selected = select_checkpoint(training_scores)
    training = evaluate_period(windows["training"], data, models, {
        "ppo_selected": loaded[selected], "ppo_final": loaded[CHECKPOINTS[-1]]})
    development = evaluate_period(windows["development"], data, dev_model, {
        "ppo_selected": loaded[selected], "ppo_final": loaded[CHECKPOINTS[-1]]}, development=True)
    gates = spec["screen_gates"]
    screen = {
        "supervised": passes(training["supervised"]["groups"], gates),
        "ppo_selected": passes(training["ppo_selected"]["groups"], gates),
        "ppo_final": passes(training["ppo_final"]["groups"], gates),
    }
    passed = all(screen.values())
    result = dict(
        protocol=PROTOCOL, seed=seed, selected_steps=selected, checkpoints=list(CHECKPOINTS),
        training_scores=training_scores, screen=screen, passed=passed,
        next_seeds=[23, 37] if passed else [],
        results={"training": training, "development": development},
        models={str(year): models[year] for year in models},
        development_model=dev_model, inputs=spec,
        training_performed=True, development_evaluated=True,
        development_used_for_selection=False, retired_test_access=False,
        performance_promotion=False)
    write_once(Path(output) / "evaluation.json", canonical(result))
    return result


if __name__ == "__main__":
    run()
