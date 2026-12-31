"""Frozen walk-forward screen for the five-session leave-long volatility-trend interaction."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.leave_long import profit_goal, robustness, summarize_arm
from rl_stocks.evaluation.leave_long_interaction_spec import (
    OUTPUT,
    PROTOCOL,
    ROOT,
    parent_evaluation,
    protocol,
)
from rl_stocks.evaluation.short_permission import (
    ACTION,
    _run_record,
    panels,
    passes,
    passes_rising_years,
    replay_constant,
)
from rl_stocks.runtime.colab.guard import require_colab_cpu
from rl_stocks.training.supervised.leave_long import predict as predict_parent
from rl_stocks.training.supervised.leave_long_interaction import CONFIG, action, fit, predict
from rl_stocks.training.supervised.open_hold import (
    action_from_forecast,
    annual_models,
    development_model,
    forecast,
    original_episodes,
)


def replay(episode, models, arm, config=CONFIG):
    bars = [Bar(**b) for b in episode["bars"]]
    sim = Simulator(config)
    rows = []
    switches = 0
    counts = dict(long=0, cash=0, short=0)
    previous = None
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        model = models.get("frozen") or models[max(before.session[:4], "2018")]
        features = episode["features"][i]
        if arm == "candidate":
            request = action(*predict(model, features))
        elif arm == "parent_candidate":
            request = action(*predict_parent(model, features))
        elif arm == "control":
            request = action_from_forecast(forecast(model, features))
        else:
            raise ValueError(f"unsupported arm: {arm}")
        side = request[0]
        counts[{1: "long", 0: "cash", -1: "short"}[side]] += 1
        switches += int(previous is not None and previous != side)
        previous = side
        row = sim.advance(request, before, after, episode["atr"][i])
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
        rows.append(dict(row, session=after.session))
    record = _run_record(episode, rows, sim.portfolio.events, config, switches)
    return dict(record, requests=counts)


def evaluate_period(episodes, models, years, parent_spec):
    always = {k: replay_constant(e, ACTION) for k, e in episodes.items()}
    holding = {}
    for k, r in always.items():
        held = r["baselines"]["buy_hold"]
        holding[k] = dict(
            symbol=r["symbol"],
            rows=held["rows"],
            metrics=held["metrics"],
            baselines=r["baselines"],
            switches=0,
            directional=dict(
                short_return_contribution=0.,
                short_net_pnl=0.,
                long_net_pnl=held["metrics"]["net_return"] * CONFIG.initial_equity,
                max_equity_reconciliation_error=None,
            ),
        )
    result = dict(holding=summarize_arm(holding, years), always_long=summarize_arm(always, years))
    arm_runs = {}
    for arm in ("control", "parent_candidate", "candidate"):
        runs = {k: replay(e, models[arm], arm) for k, e in episodes.items()}
        arm_runs[arm] = runs
        result[arm] = summarize_arm(runs, years)
        result[arm]["requests"] = {
            side: sum(r["requests"][side] for r in runs.values())
            for side in ("long", "cash", "short")
        }
        if arm in ("parent_candidate", "candidate"):
            diagnostics = {}
            for group in ("stocks", "etfs"):
                batch = [r for r in runs.values() if (r["symbol"] in UNIVERSE) == (group == "etfs")]
                diagnostics[group] = robustness(batch, parent_spec["profit_goal"])
            result[arm]["robustness"] = diagnostics
            result[arm]["profit_goal_met"] = profit_goal(result[arm]["groups"], diagnostics, parent_spec)
    return result


def screen(training, parent_spec, parent_eval):
    control = training["control"]["groups"]["all"]["net"]
    ref = parent_spec["control_reproduction"]
    reproduced = abs(control - ref["training_supervised_net"]) <= ref["tolerance_pp"]
    parent_reproduced = (
        canonical(training["parent_candidate"])
        == canonical(parent_eval["results"]["training"]["candidate"])
    )
    candidate = training["candidate"]
    window = passes(candidate["groups"], parent_spec["screen_gates"])
    rising = passes_rising_years(candidate["years"], parent_spec["screen_gates"])
    return dict(
        control_reproduced=reproduced,
        parent_reproduced=parent_reproduced,
        window=window,
        rising_years=rising,
        passed=bool(reproduced and parent_reproduced and window and rising),
    )


def trial(seed, train, windows, parent_spec, parent_eval):
    require_colab_cpu()
    np.random.seed(seed)
    models = {
        "training": {
            "candidate": {y: fit(train, y + "-01-01") for y in parent_spec["year_slices"]["training"]},
            "parent_candidate": parent_eval["models"]["training"]["candidate"],
            "control": {str(y): m for y, m in annual_models(train).items()},
        },
        "development": {
            "candidate": {"frozen": fit(train)},
            "parent_candidate": parent_eval["models"]["development"]["candidate"],
            "control": {"frozen": development_model(train)},
        },
    }
    results = {
        p: evaluate_period(eps, models[p], parent_spec["year_slices"][p], parent_spec)
        for p, eps in windows.items()
    }
    if (canonical(results["development"]["parent_candidate"])
            != canonical(parent_eval["results"]["development"]["candidate"])):
        raise ValueError("frozen parent development comparator mismatch")
    return dict(
        seed=seed,
        models=models,
        results=results,
        screen=screen(results["training"], parent_spec, parent_eval),
    )


def run(output=OUTPUT):
    require_colab_cpu()
    spec = protocol(ROOT)
    parent_spec = spec["parent"]
    parent_eval = parent_evaluation(ROOT)
    data = read_dataset(ROOT / "data/datasets" / spec["dataset"])
    windows = panels(data, parent_spec)
    train = original_episodes(data, "train")
    trials = []
    for seed in parent_spec["seeds"]:
        trials.append(trial(seed, train, windows, parent_spec, parent_eval))
        if seed == 11 and not trials[0]["screen"]["passed"]:
            break
    passed = all(t["screen"]["passed"] for t in trials)
    diagnostic = {}
    if passed:
        for p, episodes in windows.items():
            models = trials[0]["models"][p]["candidate"]
            runs = {
                k: replay(e, models, "candidate", replace(CONFIG, fee_bps=0.))
                for k, e in episodes.items()
            }
            diagnostic[p] = summarize_arm(runs, parent_spec["year_slices"][p])
    result = dict(
        protocol=PROTOCOL,
        parent_protocol=spec["parent_protocol"],
        parent_evaluation=spec["parent_evaluation"],
        inputs=spec,
        **trials[0],
        confirmations=trials[1:],
        passed=passed,
        zero_fee=diagnostic,
        training_performed=True,
        development_evaluated=True,
        development_used_for_selection=False,
        retired_test_access=False,
        performance_promotion=False,
    )
    write_once(Path(output) / "evaluation.json", canonical(result))
    return result


if __name__ == "__main__":
    run()
