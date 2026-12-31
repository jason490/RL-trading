"""Matched short-permission screen under the open-hold contract."""

from pathlib import Path
from statistics import mean, median

from rl_stocks.core.contracts import UNIVERSE, Bar, canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.short_permission_spec import OUTPUT, PROTOCOL, ROOT, protocol
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.runtime.colab.guard import require_colab_cpu
from rl_stocks.training.supervised.short_permission import (
    annual_models, development_model, original_episodes, replay_arm)

ACTION = (1.0, 1.0, 1.0, 1.0)
ARMS = ("holding", "always_long", "control", "candidate")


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
    if (set(e["symbol"] for e in train.values()) != expected
            or set(e["symbol"] for e in development.values()) != expected):
        raise ValueError("original 26-symbol panel required")
    return {"training": train, "development": development}


def _run_record(episode, rows, events, config, switches=0):
    return dict(symbol=episode["symbol"], metrics=metrics(rows, events, config.initial_equity),
                directional=directional_attribution(episode, rows, events, config.initial_equity),
                baselines=baselines(episode, config), rows=rows, events=events, switches=switches)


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


def year_return(rows, year, initial=100000.0):
    previous = initial
    start = end = None
    for row in rows:
        session_year = int(row["session"][:4])
        if session_year < year:
            previous = row["equity"]
        elif session_year == year:
            if start is None:
                start = previous
            end = row["equity"]
    if start is None or end is None or start <= 0:
        raise ValueError("complete year slice required")
    return 100 * (end / start - 1)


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
            switches=mean(r.get("switches", 0) for r in batch.values()),
            decliners=declines["count"],
            positive_and_short=declines["positive_policy_and_short_pnl_count"])
    return result


def summarize_years(runs, years):
    result = {}
    for year in years:
        nets = [year_return(r["rows"], int(year)) for r in runs.values()]
        holds = [year_return(r["baselines"]["buy_hold"]["rows"], int(year)) for r in runs.values()]
        result[str(year)] = dict(
            net=mean(nets), holding=mean(holds), excess=mean(n - h for n, h in zip(nets, holds)),
            rising=mean(holds) > 0)
    return result


def passes(groups, gates):
    stocks, etfs = groups["stocks"], groups["etfs"]
    return (stocks["excess"] >= gates["minimum_stock_excess_pp"]
            and etfs["excess"] >= gates["minimum_etf_excess_pp"]
            and stocks["median_stock_excess"] >= gates["minimum_median_stock_excess_pp"]
            and stocks["drawdown"] >= stocks["holding_drawdown"] - gates["maximum_drawdown_gap_pp"]
            and etfs["drawdown"] >= etfs["holding_drawdown"] - gates["maximum_drawdown_gap_pp"])


def passes_rising_years(years, gates):
    rising = [row for row in years.values() if row["rising"]]
    return bool(rising) and all(
        row["excess"] >= gates["minimum_rising_year_excess_pp"] for row in rising)


def evaluate_period(episodes, models, years, *, development=False):
    arms = {
        "holding": {k: (lambda held: dict(
            symbol=e["symbol"], metrics=held["metrics"],
            directional=dict(short_return_contribution=0., short_net_pnl=0.),
            baselines=dict(buy_hold=held), rows=held["rows"], events=[], switches=0))(
            baselines(e, open_hold_config())["buy_hold"])
                    for k, e in episodes.items()},
        "always_long": {k: replay_constant(e, ACTION) for k, e in episodes.items()},
    }
    for arm in ("control", "candidate"):
        arms[arm] = {}
        for key, episode in episodes.items():
            replay = replay_arm(episode, models, arm=arm, development=development)
            arms[arm][key] = _run_record(
                episode, replay["rows"], replay["events"], replay["config"], replay["switches"])
    return {arm: dict(groups=summarize(runs),
                      years=summarize_years(runs, years),
                      symbols={r["symbol"]: dict(net=100 * r["metrics"]["net_return"],
                                                 holding=100 * r["baselines"]["buy_hold"]["metrics"]["net_return"],
                                                 drawdown=100 * r["metrics"]["max_drawdown"],
                                                 short=100 * r["directional"]["short_return_contribution"])
                               for r in runs.values()})
            for arm, runs in arms.items()}


def run(output=OUTPUT):
    require_colab_cpu()
    spec = protocol()
    data = read_dataset(ROOT / "data/datasets" / spec["dataset"])
    windows = panels(data, spec)
    train_eps = original_episodes(data, "train")
    models = annual_models(train_eps)
    dev_model = development_model(train_eps)
    training = evaluate_period(windows["training"], models, spec["year_slices"]["training"])
    development = evaluate_period(windows["development"], dev_model, spec["year_slices"]["development"],
                                  development=True)
    control_net = training["control"]["groups"]["all"]["net"]
    published = spec["control_reproduction"]
    reproduced = abs(control_net - published["training_supervised_net"]) <= published["tolerance_pp"]
    window = passes(training["candidate"]["groups"], spec["screen_gates"])
    rising = passes_rising_years(training["candidate"]["years"], spec["screen_gates"])
    screen = {"candidate": bool(window and rising), "window": window, "rising_years": rising}
    passed = bool(reproduced and screen["candidate"])
    result = dict(
        protocol=PROTOCOL, seed=11, screen=screen, passed=passed,
        control_reproduced=reproduced, next_seeds=[23, 37] if passed else [],
        results={"training": training, "development": development},
        models={str(year): models[year] for year in models},
        development_model=dev_model,
        inputs=spec, training_performed=True, development_evaluated=True,
        development_used_for_selection=False, retired_test_access=False,
        performance_promotion=False)
    write_once(Path(output) / "evaluation.json", canonical(result))
    return result


if __name__ == "__main__":
    run()
