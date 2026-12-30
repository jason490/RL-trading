"""Measure same-date loss clustering and strictly lagged panel frequencies."""

from bisect import bisect_left
import json

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.evaluation.risk_calibration import periods
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import session_trees_spec as study
from rl_stocks.training.supervised.session_risk_data import validate

ROOT = study.ROOT / "results/session-trees-2026-12-28"
IDENTITY = "0ffb1daab91269b16947705d7ae75c6a9aea714d36878cb1c5e758a28d65acda"


def lagged(releases, outcomes, decisions, window):
    """Mean across the last window of complete panels released before each decision."""
    y = np.asarray(outcomes)
    times = list(map(timestamp, releases))
    if (window < 1 or times != sorted(set(times)) or y.ndim != 3 or len(y) != len(times)
            or y.shape[2] != 2 or not y.shape[1] or not np.isin(y, [0, 1]).all()):
        raise ValueError("ordered complete binary panels required")
    ends = [bisect_left(times, timestamp(d)) for d in decisions]
    if not ends or min(ends) < window:
        raise ValueError("insufficient eligible panels")
    return np.asarray([y[i-window:i].mean(axis=(0, 1)) for i in ends])


def decompose(errors):
    if errors.ndim != 2 or min(errors.shape) < 1 or not np.isfinite(errors).all():
        raise ValueError("finite dates by instruments required")
    shared = errors.mean(axis=1, keepdims=True)
    total = float(np.square(errors).mean())
    common = float(np.square(shared).mean())
    within = float(np.square(errors-shared).mean())
    np.testing.assert_allclose(total, common+within, atol=1e-12, rtol=0)
    return dict(total=total, shared=common, within=within)


def describe(actual, estimates):
    if actual.ndim != 2 or actual.shape[1] < 2 or not np.isin(actual, [0, 1]).all():
        raise ValueError("at least two stocks per date required")
    count = actual.sum(axis=1)
    n = actual.shape[1]
    base = float(actual.mean())
    joint = float((count*(count-1)).mean()/(n*(n-1)))
    return dict(dates=len(actual), instruments=n, rate=base, joint=joint,
                peer_rate_given_loss=joint/base if base else None,
                majority_dates=int((2*count > n).sum()),
                models={k: decompose(p-actual) for k, p in estimates.items()})


def audit():
    path = ROOT/"evaluation.json"
    if checksum(path) != IDENTITY:
        raise ValueError("verified tree results required")
    report = json.loads(path.read_bytes())
    spec = study.protocol()
    rows = validate(read_dataset(study.ROOT/"data/datasets"/study.PAYLOAD))["rows"]
    keys = [r[0] for r in rows[:26]]
    stocks = [i for i, k in enumerate(keys) if k.split("-")[0] not in UNIVERSE]
    if len(stocks) != 22 or len(set(keys)) != 26:
        raise ValueError("fixed reference panel required")
    dates = []
    for i in range(0, len(rows), 26):
        batch = rows[i:i+26]
        decision, entry, release = batch[0][1:4]
        if ([r[0] for r in batch] != keys or any(r[1:4] != batch[0][1:4] for r in batch)
                or not timestamp(decision) < timestamp(entry) < timestamp(release)):
            raise ValueError("aligned full panels required")
        dates.append((decision, entry, release))
    outcomes = np.asarray([r[5] for r in rows]).reshape(-1, 26, 2)
    indices = [i for i, d in enumerate(dates) if int(d[1][:4]) in spec["years"]]
    if len(indices) != 735:
        raise ValueError("matched probe dates required")
    y = outcomes[indices]
    lag = lagged([d[2] for d in dates], outcomes[:, stocks], [dates[i][0] for i in indices], spec["block"])
    masks = periods([dates[i][1:] for i in indices])
    for year in spec["years"]:
        masks[str(year)] = np.array([dates[i][1][:4] == str(year) for i in indices])
    folder = study.ROOT/"artifacts/colab"/report["session"]/"retrieved/artifacts/session_trees"
    results = {}
    for seed in spec["seeds"]:
        forecasts = {"separated": [], "volatility": [], "prior": []}
        for year in spec["years"]:
            ids = [r[:4] for r in rows if r[2][:4] == str(year)]
            for arm in spec["arms"]:
                name = f"{year}-{arm}-{seed}"
                file = folder/(name+".json")
                if checksum(file) != report["model_files"][file.name]:
                    raise ValueError("changed forecast archive")
                record = json.loads(file.read_bytes())
                if digest(ids) != record["metadata"]["keys_sha256"]:
                    raise ValueError("order mismatch")
                p = np.asarray(record["predictions"]).reshape(-1, 26, 2)
                np.testing.assert_allclose(np.square(p-y[masks[str(year)]]).mean(),
                                           report["cells"][name]["brier"], atol=1e-12, rtol=0)
                forecasts[arm].append(p)
                if arm == "volatility":
                    forecasts["prior"].append(np.broadcast_to(record["metadata"]["prior"], p.shape))
        models = {k: np.concatenate(v) for k, v in forecasts.items()}
        models["recent"] = np.broadcast_to(lag[:, None, :], y.shape)
        results[str(seed)] = {
            label: {side: describe(y[mask][:, stocks, j], {k: v[mask][:, stocks, j] for k, v in models.items()})
                    for j, side in enumerate(("short", "long"))}
            for label, mask in masks.items()}
    return dict(seeds=results, reference=IDENTITY, window=spec["block"], training_performed=False,
                performance_promotion=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(ROOT/"shared-risk.json", (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
