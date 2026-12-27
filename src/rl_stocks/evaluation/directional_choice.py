"""Replay frozen annual forecasts with voluntary cash excluded from the action set."""

import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.carry_concentration import EVALUATION, STUDY
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.peer import replay_cell
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.carry import predict
from rl_stocks.training.supervised.carry_data import folds
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.carry_spec import PAYLOAD, ROOT, protocol as parent

PROTOCOL = "9e63a7ec7bd615f1d0629b0213eb885a275d7458f54d908118fa2a352bf3f537"
OUTPUT = ROOT / "results/directional-choice-2026-12-27/evaluation.json"


def protocol():
    path = ROOT / "configs/experiments/directional_choice.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed action comparison required")
    return json.loads(path.read_bytes())


def directional(payoffs):
    """Index by previous request + 1. The unreachable center uses the initial long prior."""
    p = np.asarray(payoffs, dtype=float)
    spec = parent()
    if (p.ndim != 3 or p.shape[0] != spec["replicates"] or not p.shape[1]
            or p.shape[2] != 2 or not np.isfinite(p).all()):
        raise ValueError("paired short and long payoffs required")
    spread = p[:, :, 1] - p[:, :, 0]
    advantage = spread.mean(axis=0)
    hurdle = spread.std(axis=0) + spec["margin"]
    short_prior = np.where(advantage > hurdle, 1, -1)
    long_prior = np.where(-advantage > hurdle, -1, 1)
    return np.column_stack((short_prior, long_prior, long_prior))


def restore(report, payload):
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/carry"
    ids = {y: [tuple(r[:3]) for r in payload["rows"] if r[2][:4] == str(y)] for y in parent()["years"]}
    tables = {}
    for name, meta, _, (xp, _), _ in folds(payload):
        path = folder / (name + ".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("changed annual model")
        record = json.loads(path.read_bytes())
        _, base = check_record(record, meta, xp)
        changed = directional(predict(record["weights"], xp)[:, :, :2])
        group = f"{meta['arm']}-{meta['seed']}"
        original, alternative = tables.setdefault(group, ({}, {}))
        for key, old, new in zip(ids[meta["year"]], base.tolist(), changed.tolist(), strict=True):
            if key in original:
                raise ValueError("duplicate decision")
            original[key], alternative[key] = old, new
    return tables


def paired(days, dates, gain):
    days = np.asarray(days, dtype=float)
    if (days.shape != (len(dates),) or len(dates) < 2 or not np.isfinite(days).all()
            or sorted(set(dates)) != dates or not np.isclose(days.sum(), gain*100, atol=1e-8, rtol=0)):
        raise ValueError("paired equity changes must reconcile")
    return dict(gain_pp=float(days.sum()), best_day=dates[days.argmax()],
                excluding_best_pp=float(days.sum()-days.max()))


def gate(pairs, constant, dates):
    spec = protocol()
    if set(pairs) != set(spec["seeds"]):
        raise ValueError("three paired seeds required")

    def assess(batch):
        cells, controls, gains = zip(*batch, strict=True)
        score = mean(c["score"] for c in cells)
        days = np.mean(gains, axis=0)
        original = paired(days[0], dates, score-mean(c["score"] for c in controls))
        long = paired(days[1], dates, score-constant["score"])
        overnight = mean(c["attribution"]["overnight"]-b["attribution"]["overnight"]
                         for c, b in zip(cells, controls, strict=True))
        stock, etf = [mean(c["groups"][g]["excess_return"] for c in cells) for g in ("stock", "etf")]
        median = mean(c["groups"]["stock"]["median_excess_return"] for c in cells)
        worse = mean(c["holding_drawdown"]-c["mean_max_drawdown"] for c in cells)
        gains_pp = [r[k] for k in ("gain_pp", "excluding_best_pp") for r in (original, long)]
        passed = (min(overnight, *gains_pp) > 0 and min(stock, etf, median, -worse) >= -spec["tolerance"])
        return dict(passed=passed, original=original, always_long=long, overnight_gain_pp=overnight,
                    stock_excess=stock, etf_excess=etf, median_stock_excess=median, drawdown_worsening=worse)

    seeds = {str(s): assess([item]) for s, item in pairs.items()}
    average = assess(list(pairs.values()))
    count = sum(c["passed"] for c in seeds.values())
    return dict(seeds=seeds, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def audit():
    spec = protocol()
    path = STUDY / "evaluation.json"
    if checksum(path) != EVALUATION or EVALUATION != spec["evaluation"]:
        raise ValueError("registered carry evaluation required")
    report = json.loads(path.read_bytes())
    root = ROOT / "data/datasets"
    data = read_dataset(root / parent()["dataset"])
    if (digest(data) != report["dataset"] or not report["cleanup_verified"]
            or report["holding_sha256"] != HOLDING or report["payload"] != PAYLOAD):
        raise ValueError("original verified study required")
    view = training_window(data, original_panel_only=True)
    episodes = view["episodes"]
    stocks = {e["symbol"] for e in episodes.values()} - set(UNIVERSE)
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    if [dates[0], dates[-1]] != spec["period"]:
        raise ValueError("fixed training period required")
    tables = restore(report, read_dataset(root / PAYLOAD))

    def matched(table, expected):
        cell, changes = replay_cell(view, table, {}, stocks, dates)
        if cell["paths_sha256"] != expected["paths_sha256"]:
            raise ValueError("control paths changed")
        return cell, changes.mean(axis=0)

    keys = next(iter(tables.values()))[0]
    constant, long = matched(dict.fromkeys(keys, [1]*3), report["constant_long"])
    controls = {name: matched(old, report["cells"][name]) for name, (old, _) in tables.items()}
    cells, gates = {}, {}
    for arm in spec["arms"]:
        pairs = {}
        for seed in spec["seeds"]:
            name = f"{arm}-{seed}"
            control, previous = controls[name]
            cell, changes = replay_cell(view, tables[name][1], {}, stocks, dates)
            if "0" in cell["requests"]:
                raise ValueError("unexpected voluntary cash")
            del cell["yearly"]
            cell["control_paths_sha256"] = control["paths_sha256"]
            cells[name] = cell
            daily = changes.mean(axis=0)
            pairs[seed] = cell, control, np.stack((daily-previous, daily-long))
            print(name, "replayed", flush=True)
        gates[arm] = gate(pairs, constant, dates)
    return dict(cells=cells, gates=gates, passed=all(g["passed"] for g in gates.values()),
                protocol_sha256=PROTOCOL, evaluation_sha256=EVALUATION, holding_sha256=HOLDING,
                dataset=report["dataset"], payload=PAYLOAD, training_performed=False,
                performance_promotion=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    result = audit()
    write_once(OUTPUT, (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
    print("Passed", result["passed"])
