"""Compare stock breadth forecasts to verified trees on the same outcomes."""

import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.evaluation.session_risk import gate
from rl_stocks.evaluation.shared_risk import ROOT
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.breadth import verify
from rl_stocks.training.supervised import breadth_spec as study
from rl_stocks.training.supervised.breadth_data import folds
from rl_stocks.training.supervised.session_trees_runner import check_record

REFERENCES = ("prior", "volatility", "separated")


def controls(spec=None):
    if spec is None:
        spec = study.protocol()
    path = ROOT / "evaluation.json"
    if checksum(path) != spec["reference"]:
        raise ValueError("registered tree evaluation required")
    report = json.loads(path.read_bytes())
    folder = study.ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/session_trees"
    for name, identity in report["model_files"].items():
        if checksum(folder / name) != identity:
            raise ValueError("changed reference model")
    return report, folder


def paired(record, arm, meta, y, expected):
    old = record["metadata"]
    if old["arm"] != arm or any(old[k] != meta[k] for k in (
            "year", "seed", "training_rows", "probe_rows", "prior", "keys_sha256", "samples_sha256")):
        raise ValueError("unmatched reference folds")
    p = np.asarray(record["predictions"])
    if p.shape != y.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("unmatched probabilities")
    errors = (p-y)**2
    np.testing.assert_allclose(errors.mean(), expected, atol=1e-12, rtol=0)
    return errors


def evaluate(data, payload, folder):
    return evaluate_features(data, payload, folder, study.protocol(), folds, "breadth")


def evaluate_features(data, payload, folder, spec, generate, candidate):
    if spec["arms"] != [candidate]:
        raise ValueError("single registered feature arm required")
    if digest(data) != spec["dataset"]:
        raise ValueError("original dataset required")
    report, archive = controls(spec)
    rows = [r for r in payload["rows"] if int(r[2][:4]) in spec["years"]]
    intervals = [(r[2][:10], r[3][:10]) for r in rows]
    if (len(rows) != 735*26 or intervals != sorted(intervals)
            or [intervals[0][0], intervals[-1][0]] != spec["period"]):
        raise ValueError("matched sessions required")
    losses = {s: {k: [] for k in (candidate, *REFERENCES)} for s in spec["seeds"]}
    cells = {}
    for name, meta, _, (xp, y), _ in generate(payload):
        seed, year = meta["seed"], meta["year"]
        if (meta["arm"] != candidate or
                digest([r[:4] for r in rows if r[2][:4] == str(year)]) != meta["keys_sha256"]):
            raise ValueError("changed risk keys")
        p = check_record(json.loads((folder/(name+".json")).read_bytes()), meta, xp)
        errors = (p-y)**2
        losses[seed][candidate].append(errors)
        losses[seed]["prior"].append((np.asarray(meta["prior"])-y)**2)
        for arm in ("volatility", "separated"):
            key = f"{year}-{arm}-{seed}"
            record = json.loads((archive/(key+".json")).read_bytes())
            losses[seed][arm].append(paired(record, arm, meta, y, report["cells"][key]["brier"]))
        cells[name] = dict(brier=float(errors.mean()), prior_brier=float(losses[seed]["prior"][-1].mean()),
                           side_brier=errors.mean(axis=0).tolist(), predicted=p.mean(axis=0).tolist(),
                           observed=y.mean(axis=0).tolist(), training_rows=meta["training_rows"], rows=len(y))
    panel = {s: {k: np.concatenate(v) for k, v in batch.items()} for s, batch in losses.items()}
    checks = gate(panel, intervals, references=REFERENCES, candidate=candidate)
    return dict(cells=cells, gates=checks, reference=spec["reference"], columns=["short", "long"],
                trading_evaluated=False, development_evaluated=False, retired_test_access=False,
                performance_promotion=False)


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="breadth", description=__doc__)
