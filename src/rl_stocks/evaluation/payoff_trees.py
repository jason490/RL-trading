"""Test the frozen spread forecast against paired ridge and past-only means."""

import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.evaluation.carry_concentration import STUDY
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.payoff_trees import verify
from rl_stocks.training.supervised import payoff_trees_spec as study
from rl_stocks.training.supervised.carry_runner import check_record as verify_ridge
from rl_stocks.training.supervised.payoff_trees_runner import check_record, folds, spread

REFERENCES = ("ridge", "prior")


def compare(candidate, control, intervals):
    """Exclude every label touching the removed date or month, even at exit."""
    spec = study.protocol()
    errors = np.asarray([candidate, control], dtype=float)
    if (errors.shape != (2, len(intervals)) or not intervals or not np.isfinite(errors).all()
            or errors.min() < 0 or errors[1].sum() <= 0):
        raise ValueError("aligned squared errors required")
    annual, days, months = {}, {}, {}
    delta = errors[1]-errors[0]
    for (entry, exit_day), gain in zip(intervals, delta.tolist(), strict=True):
        if not "2018-01-02" <= entry < exit_day <= spec["through"]:
            raise ValueError("ineligible execution dates")
        year = int(entry[:4])
        annual[year] = annual.get(year, 0.) + gain
        for day in (entry, exit_day):
            days[day] = days.get(day, 0.) + gain
        for month in dict.fromkeys((entry[:7], exit_day[:7])):
            months[month] = months.get(month, 0.) + gain
    if sorted(annual) != spec["years"]:
        raise ValueError("three execution years required")
    total = float(delta.sum())
    skill = total/float(errors[1].sum())
    day, month = max(days, key=days.get), max(months, key=months.get)
    better = sum(v > 0 for v in annual.values())
    passed = (skill >= spec["minimum_skill"] and better >= spec["minimum_years"]
              and total > max(days[day], months[month]))
    return dict(skill=skill, annual_sse_gain=annual, better_years=better,
                best_date=day, excluding_date_sse_gain=total-days[day],
                best_month=month, excluding_month_sse_gain=total-months[month], passed=passed)


def gate(panel, intervals):
    spec = study.protocol()
    if set(panel) != set(spec["seeds"]):
        raise ValueError("three paired seeds required")

    def assess(batch):
        losses = {k: np.mean([v[k] for v in batch], axis=0) for k in ("trees", *REFERENCES)}
        checks = {k: compare(losses["trees"], losses[k], intervals) for k in REFERENCES}
        return dict(mse={k: float(v.mean()) for k, v in losses.items()}, checks=checks,
                    passed=all(c["passed"] for c in checks.values()))

    seeds = {str(s): assess([row]) for s, row in panel.items()}
    average = assess(list(panel.values()))
    count = sum(v["passed"] for v in seeds.values())
    return dict(seeds=seeds, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def diagnostics(p, y):
    short = p < 0
    return dict(mse=float(np.mean((p-y)**2)), correct=int(np.sum(p*y > 0)),
                shorts=int(short.sum()), correct_shorts=int(np.sum(short & (y < 0))))


def controls():
    spec = study.protocol()
    path = STUDY / "evaluation.json"
    if checksum(path) != spec["reference"]:
        raise ValueError("original ridge report required")
    report = json.loads(path.read_bytes())
    if (report["dataset"] != spec["dataset"] or report["payload"] != study.PAYLOAD
            or not report["cleanup_verified"]):
        raise ValueError("unmatched carry report")
    folder = study.ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/carry"
    return report, folder


def evaluate(data, payload, folder):
    spec = study.protocol()
    if digest(data) != spec["dataset"]:
        raise ValueError("original dataset required")
    report, archive = controls()
    rows = [r for r in payload["rows"] if int(r[2][:4]) in spec["years"] and r[5] is not None]
    intervals = [(r[2][:10], r[3][:10]) for r in rows]
    if (len(intervals) != 19110 or intervals != sorted(intervals)
            or intervals[0][0] != "2018-01-02" or intervals[-1] != ("2020-12-01", spec["through"])):
        raise ValueError("changed evaluation dates")
    cells = {}
    losses = {s: {k: [] for k in ("trees", *REFERENCES)} for s in spec["seeds"]}
    for name, meta, _, (xp, y), _ in folds(payload):
        path = archive / (name+".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("changed ridge fit")
        ridge, _ = verify_ridge(json.loads(path.read_bytes()), meta, xp)
        trees = check_record(json.loads((folder/path.name).read_bytes()), meta, xp)
        target = spread(y)
        p = dict(trees=trees[:len(y)], ridge=spread(ridge[:len(y)]),
                 prior=np.full(len(y), meta["prior"][1]-meta["prior"][0]))
        for k, forecast in p.items():
            losses[meta["seed"]][k].append((forecast-target)**2)
        cells[name] = dict(rows=len(y), training_rows=meta["training_rows"],
                           scores={k: diagnostics(v, target) for k, v in p.items()})
    panel = {s: {k: np.concatenate(v) for k, v in batch.items()} for s, batch in losses.items()}
    return dict(cells=cells, gates=gate(panel, intervals), reference=spec["reference"],
                trading_evaluated=False, development_evaluated=False, retired_test_access=False,
                performance_promotion=False)


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="payoff_trees", description=__doc__)
