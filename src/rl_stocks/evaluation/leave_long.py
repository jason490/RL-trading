"""Frozen walk-forward screen and separate historical profitability diagnostics."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.leave_long_spec import OUTPUT, PROTOCOL, ROOT, protocol
from rl_stocks.evaluation.short_permission import (
    ACTION, _run_record, panels, passes, passes_rising_years, replay_constant,
    summarize, summarize_years)
from rl_stocks.runtime.colab.guard import require_colab_cpu
from rl_stocks.training.supervised.leave_long import CONFIG, action, fit, predict
from rl_stocks.training.supervised.open_hold import (
    action_from_forecast, annual_models, development_model, forecast, original_episodes)


def replay(episode, models, arm, config=CONFIG):
    bars = [Bar(**b) for b in episode["bars"]]
    sim = Simulator(config)
    rows = []
    switches = 0
    counts = dict(long=0, cash=0, short=0)
    previous = None
    for i, (before, after) in enumerate(zip(bars, bars[1:])):
        # The initial December anchor uses the first annual fit, as in the control.
        model = models.get("frozen") or models[max(before.session[:4], "2018")]
        features = episode["features"][i]
        if arm == "candidate":
            request = action(*predict(model, features))
        else:
            request = action_from_forecast(forecast(model, features))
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


def robustness(runs, goal):
    """Equal starting capital, no rebalancing. Attribute excess on unchanged paths."""
    paths = [r["rows"] for r in runs]
    held = [r["baselines"]["buy_hold"]["rows"] for r in runs]
    dates = [row["session"] for row in paths[0]]
    if not dates or any([row["session"] for row in path] != dates for path in paths + held):
        raise ValueError("matched sessions required")

    def curve(batch):
        return [1.] + [mean(row["equity"] for row in day) / CONFIG.initial_equity
                       for day in zip(*batch)]

    net, hold = curve(paths), curve(held)
    exponent = goal["annualization_sessions"] / len(dates)
    annual = 100 * (net[-1] ** exponent - 1)
    benchmark = 100 * (hold[-1] ** exponent - 1)
    excess = [100 * (a - b) for a, b in zip(net, hold)]
    concentration = {}
    for name, width in (("day", 10), ("month", 7), ("year", 4)):
        contributions = defaultdict(float)
        for i, date in enumerate(dates):
            contributions[date[:width]] += excess[i + 1] - excess[i]
        best = max(contributions, key=contributions.get)
        concentration[name] = dict(best=best, contribution=contributions[best],
                                   residual=excess[-1] - contributions[best])
    # Month-end observations. Label partial boundary months explicitly by end date.
    ends = list({date[:7]: i for i, date in enumerate(dates, 1)}.values())
    rolling = []
    for start, end in zip([0] + ends, ends[11:]):
        a = 100 * (net[end] / net[start] - 1)
        b = 100 * (hold[end] / hold[start] - 1)
        rolling.append(dict(first=dates[start], last=dates[end - 1], net=a, holding=b, excess=a-b))
    return dict(annual_net=annual, annual_holding=benchmark, annual_excess=annual-benchmark,
                concentration=concentration, rolling_12_months=rolling)


def profit_goal(groups, diagnostics, spec):
    for group, stats in diagnostics.items():
        row = groups[group]
        if (stats["annual_net"] <= 0
                or stats["annual_excess"] < spec["profit_goal"]["minimum_annualized_excess_pp"]
                or row["holding_drawdown"] - row["drawdown"] > spec["screen_gates"]["maximum_drawdown_gap_pp"]
                or any(c["residual"] <= 0 for c in stats["concentration"].values())):
            return False
    return groups["stocks"]["median_stock_excess"] > 0


def summarize_arm(runs, years):
    symbols = {}
    for r in runs.values():
        metrics, direction = r["metrics"], r["directional"]
        symbols[r["symbol"]] = dict(
            net=100 * metrics["net_return"], holding=100 * r["baselines"]["buy_hold"]["metrics"]["net_return"],
            drawdown=100 * metrics["max_drawdown"], costs=metrics["costs"], switches=r["switches"],
            long_pnl=direction["long_net_pnl"], short_pnl=direction["short_net_pnl"],
            reconciliation_error=direction["max_equity_reconciliation_error"])
    return dict(groups=summarize(runs), years=summarize_years(runs, years), symbols=symbols)


def evaluate_period(episodes, models, years, spec):
    always = {k: replay_constant(e, ACTION) for k, e in episodes.items()}
    holding = {}
    for k, r in always.items():
        held = r["baselines"]["buy_hold"]
        holding[k] = dict(symbol=r["symbol"], rows=held["rows"], metrics=held["metrics"],
                          baselines=r["baselines"], switches=0,
                          directional=dict(short_return_contribution=0., short_net_pnl=0.,
                                           long_net_pnl=held["metrics"]["net_return"] * CONFIG.initial_equity,
                                           max_equity_reconciliation_error=None))
    result = dict(holding=summarize_arm(holding, years), always_long=summarize_arm(always, years))
    for arm in ("control", "candidate"):
        runs = {k: replay(e, models[arm], arm) for k, e in episodes.items()}
        result[arm] = summarize_arm(runs, years)
        result[arm]["requests"] = {side: sum(r["requests"][side] for r in runs.values())
                                   for side in ("long", "cash", "short")}
    diagnostics = {}
    for group in ("stocks", "etfs"):
        batch = [r for r in runs.values() if (r["symbol"] in UNIVERSE) == (group == "etfs")]
        diagnostics[group] = robustness(batch, spec["profit_goal"])
    candidate = result["candidate"]
    candidate["robustness"] = diagnostics
    candidate["profit_goal_met"] = profit_goal(candidate["groups"], diagnostics, spec)
    return result


def screen(training, spec):
    control = training["control"]["groups"]["all"]["net"]
    ref = spec["control_reproduction"]
    reproduced = abs(control - ref["training_supervised_net"]) <= ref["tolerance_pp"]
    candidate = training["candidate"]
    window = passes(candidate["groups"], spec["screen_gates"])
    rising = passes_rising_years(candidate["years"], spec["screen_gates"])
    return dict(control_reproduced=reproduced, window=window, rising_years=rising,
                passed=reproduced and window and rising)


def trial(seed, train, windows, spec):
    require_colab_cpu()
    np.random.seed(seed)  # Closed-form ridge is deterministic across these repeats.
    models = {
        "training": {
            "candidate": {y: fit(train, y + "-01-01") for y in spec["year_slices"]["training"]},
            "control": {str(y): m for y, m in annual_models(train).items()}},
        "development": {"candidate": {"frozen": fit(train)},
                        "control": {"frozen": development_model(train)}}}
    results = {p: evaluate_period(eps, models[p], spec["year_slices"][p], spec)
               for p, eps in windows.items()}
    return dict(seed=seed, models=models, results=results, screen=screen(results["training"], spec))


def run(output=OUTPUT):
    require_colab_cpu()
    spec = protocol()
    data = read_dataset(ROOT / "data/datasets" / spec["dataset"])
    windows = panels(data, spec)
    train = original_episodes(data, "train")
    trials = []
    for seed in spec["seeds"]:
        trials.append(trial(seed, train, windows, spec))
        if seed == 11 and not trials[0]["screen"]["passed"]:
            break
    passed = all(t["screen"]["passed"] for t in trials)
    diagnostic = {}
    if passed:
        for p, episodes in windows.items():
            models = trials[0]["models"][p]["candidate"]
            runs = {k: replay(e, models, "candidate", replace(CONFIG, fee_bps=0.))
                    for k, e in episodes.items()}
            diagnostic[p] = summarize_arm(runs, spec["year_slices"][p])
    result = dict(protocol=PROTOCOL, inputs=spec, **trials[0], confirmations=trials[1:], passed=passed, zero_fee=diagnostic,
                  training_performed=True, development_evaluated=True,
                  development_used_for_selection=False, retired_test_access=False,
                  performance_promotion=False)
    write_once(Path(output) / "evaluation.json", canonical(result))
    return result


if __name__ == "__main__":
    run()
