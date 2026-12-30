"""Evaluate frozen one-session loss probabilities without choosing trading actions."""

import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.session_risk import verify
from rl_stocks.training.supervised import session_risk_spec as study
from rl_stocks.training.supervised.session_risk_data import folds
from rl_stocks.training.supervised.session_risk_runner import check_record


def compare(errors, reference, intervals):
    """Use Brier losses for each symbol and side. Deletion touches entry and exit dates."""
    spec = study.protocol()
    errors, reference = np.asarray(errors), np.asarray(reference)
    if (errors.shape != (len(intervals), 2) or reference.shape != errors.shape
            or not np.isfinite([errors, reference]).all()
            or min(errors.min(), reference.min()) < 0 or max(errors.max(), reference.max()) > 1):
        raise ValueError("paired finite Brier losses required")
    delta = reference-errors
    ref = reference.sum(axis=0)
    if min(ref) <= 0:
        raise ValueError("positive reference loss required")
    years, touch = {}, {}
    march = 0.
    for (entry, exit_day), gain in zip(intervals, delta.sum(axis=1).tolist(), strict=True):
        if not entry < exit_day <= "2020-12-02":
            raise ValueError("ordered training-only execution dates required")
        year = int(entry[:4])
        years[year] = years.get(year, 0.)+gain
        for day in (entry, exit_day):
            touch[day] = touch.get(day, 0.)+gain
        if entry[:7] == "2020-03" or exit_day[:7] == "2020-03":
            march += gain
    if set(years) != set(spec["years"]) or not any(d.startswith("2020-03") for d in touch):
        raise ValueError("all years and March 2020 required")
    strongest = max(touch, key=touch.get)
    total = float(delta.sum())
    skill = total / float(ref.sum())
    by_side = (delta.sum(axis=0)/ref).tolist()
    better = sum(gain > 0 for gain in years.values())
    passed = (skill >= spec["minimum_skill"] and min(by_side) > 0 and better >= spec["minimum_years"]
              and total > max(touch[strongest], march))
    return dict(skill=skill, short_skill=by_side[0], long_skill=by_side[1], better_years=better,
                annual_sse_gain=years, strongest_session=strongest, without_strongest_sse_gain=total-touch[strongest],
                without_march_sse_gain=total-march, passed=passed)


def gate(losses, intervals, *, references=("volatility", "prior"), candidate="separated"):
    spec = study.protocol()
    if set(losses) != set(spec["seeds"]):
        raise ValueError("all paired seeds required")

    def assess(batch):
        if any(set(row) != {candidate, *references} for row in batch):
            raise ValueError("all registered forecasts required")
        avg = {k: np.mean([r[k] for r in batch], axis=0) for k in batch[0]}
        checks = {k: compare(avg[candidate], avg[k], intervals) for k in references}
        return dict(brier={k: float(v.mean()) for k, v in avg.items()}, checks=checks,
                    passed=all(c["passed"] for c in checks.values()))

    seeds = {str(seed): assess([row]) for seed, row in losses.items()}
    average = assess(list(losses.values()))
    count = sum(row["passed"] for row in seeds.values())
    return dict(seeds=seeds, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def evaluate(data, payload, folder):
    return score_panel(data, payload, folder, check_record)


def score_panel(data, payload, folder, restore, *, logistic=None):
    spec = study.protocol()
    if digest(data) != spec["dataset"]:
        raise ValueError("locked price dataset required")
    rows = [r for r in payload["rows"] if int(r[2][:4]) in spec["years"]]
    intervals = [(r[2][:10], r[3][:10]) for r in rows]
    if (len(intervals) != 735*26 or [intervals[0][0], intervals[-1][0]] != spec["period"]
            or intervals != sorted(intervals)):
        raise ValueError("complete execution panel required")
    references = ("volatility", "prior") if logistic is None else ("volatility", "prior", "logistic")
    losses = {s: {k: [] for k in (*references, "separated")} for s in spec["seeds"]}
    cells = {}
    for name, meta, _, (xp, y), _ in folds(payload):
        predicted = restore(json.loads((folder/(name+".json")).read_bytes()), meta, xp)
        ids = [r[:4] for r in rows if int(r[2][:4]) == meta["year"]]
        if digest(ids) != meta["keys_sha256"]:
            raise ValueError("misaligned predictions")
        arm, seed = meta["arm"], meta["seed"]
        error = (predicted-y)**2
        prior = (np.asarray(meta["prior"])-y)**2
        losses[seed][arm].append(error)
        if arm == "volatility":
            losses[seed]["prior"].append(prior)
        elif logistic is not None:
            losses[seed]["logistic"].append((logistic(name, meta, xp)-y)**2)
        cells[name] = dict(rows=len(y), training_rows=meta["training_rows"], brier=float(error.mean()),
                           prior_brier=float(prior.mean()), side_brier=error.mean(axis=0).tolist(),
                           observed=y.mean(axis=0).tolist(), predicted=predicted.mean(axis=0).tolist())
    paired = {s: {k: np.concatenate(v) for k, v in batch.items()} for s, batch in losses.items()}
    return dict(cells=cells, gates=gate(paired, intervals, references=references), columns=["short", "long"],
                trading_evaluated=False, performance_promotion=False,
                development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="session_risk", description=__doc__)
