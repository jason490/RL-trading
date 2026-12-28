"""Describe calibration of immutable loss forecasts without changing probabilities."""

import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import session_risk_spec as study
from rl_stocks.training.supervised.session_risk_data import validate

STUDY = study.ROOT / "results/session-risk-2026-12-27"
EVALUATION = "5a097ff934d0926c77bcf179ed23927c40d1d3fc95b83912f407e435b320e3f8"
BINS = (0., .05, .10, .25, .50, .75, 1.)


def measure(p, y, prior):
    if (p.ndim != 1 or p.shape != y.shape or p.shape != prior.shape or not len(y)
            or not np.isin(y, [0, 1]).all() or not np.isfinite([p, prior]).all()
            or min(p.min(), prior.min()) < 0 or max(p.max(), prior.max()) > 1):
        raise ValueError("aligned probabilities, frequencies and events required")
    return dict(count=len(y), predicted=float(p.mean()), observed=float(y.mean()),
                history=float(prior.mean()), sse=float(np.square(p-y).sum()),
                prior_sse=float(np.square(prior-y).sum()),
                excess_sse=float((np.square(p-y)-np.square(prior-y)).sum()))


def calibration(p, y, prior):
    total = measure(p, y, prior)
    indices = np.searchsorted(BINS[1:-1], p, side="right")
    groups = {}
    for i in range(len(BINS)-1):
        mask = indices == i
        if mask.any():
            groups[str(BINS[i])] = measure(p[mask], y[mask], prior[mask])
    if sum(g["count"] for g in groups.values()) != len(y):
        raise ValueError("probability partition mismatch")
    np.testing.assert_allclose(sum(g["excess_sse"] for g in groups.values()), total["excess_sse"], atol=1e-9)
    return dict(total=total, bins=groups)


def periods(intervals):
    march = np.array([any(d.startswith("2020-03") for d in pair) for pair in intervals])
    return {"full": np.ones(len(intervals), dtype=bool), "march": march, "other": ~march}


def audit(folder=STUDY, identity=EVALUATION, directory="session_risk"):
    path = folder / "evaluation.json"
    if checksum(path) != identity:
        raise ValueError("registered evaluation required")
    report = json.loads(path.read_bytes())
    spec = study.protocol()
    folder = study.ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts" / directory
    rows = validate(read_dataset(study.ROOT / "data/datasets" / study.PAYLOAD))["rows"]
    panel = {y: [r for r in rows if r[2][:4] == str(y)] for y in spec["years"]}
    intervals = [(r[2], r[3]) for group in panel.values() for r in group]
    masks = periods(intervals)
    results = {}
    for arm in spec["arms"]:
        groups = []
        for seed in spec["seeds"]:
            parts = []
            for year, year_rows in panel.items():
                key = f"{year}-{arm}-{seed}"
                file = folder / (key+".json")
                if checksum(file) != report["model_files"][file.name]:
                    raise ValueError("changed probability archive")
                record = json.loads(file.read_bytes())
                if digest([r[:4] for r in year_rows]) != record["metadata"]["keys_sha256"]:
                    raise ValueError("changed forecast alignment")
                p = np.asarray(record["predictions"])
                y = np.asarray([r[5] for r in year_rows])
                h = np.broadcast_to(record["metadata"]["prior"], y.shape)
                if p.shape != (len(year_rows), 2):
                    raise ValueError("both directions required")
                for x, field in ((p, "brier"), (h, "prior_brier")):
                    np.testing.assert_allclose(np.square(x-y).mean(), report["cells"][key][field],
                                               atol=1e-12, rtol=0)
                parts.append(np.stack((p, y, h)))
            groups.append(np.concatenate(parts, axis=1))
        combined = {}
        for name, mask in masks.items():
            p, y, h = np.concatenate([r[:, mask] for r in groups], axis=1)
            combined[name] = dict(pooled=calibration(p.ravel(), y.ravel(), h.ravel()),
                                  short=measure(p[:, 0], y[:, 0], h[:, 0]),
                                  long=measure(p[:, 1], y[:, 1], h[:, 1]))
        expected = report["gates"]["seed_mean"]["brier"][arm]
        total = combined["full"]["pooled"]["total"]
        np.testing.assert_allclose(total["sse"]/total["count"], expected, rtol=0, atol=1e-12)
        for metric in ("count", "sse", "prior_sse"):
            subtotal = sum(combined[k]["pooled"]["total"][metric] for k in ("march", "other"))
            np.testing.assert_allclose(subtotal, total[metric], atol=1e-9, rtol=0)
        results[arm] = combined
    return dict(arms=results, evaluation=identity, bins=BINS, seeds=spec["seeds"],
                training_performed=False, retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", action="store_true")
    if parser.parse_args().trees:
        directory = study.ROOT / "results/session-trees-2026-12-28"
        result = audit(directory, "0ffb1daab91269b16947705d7ae75c6a9aea714d36878cb1c5e758a28d65acda", "session_trees")
    else:
        directory, result = STUDY, audit()
    write_once(directory/"calibration.json", (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
