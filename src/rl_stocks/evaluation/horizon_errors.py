"""Account for gains in frozen two-action forecast error by direction and date."""

import json

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.horizon_requests import EVALUATION, STUDY
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_runner import check_horizons
from rl_stocks.training.supervised.horizon import PAYLOAD, ROOT, folds, protocol
from rl_stocks.training.supervised.peer import groups


def decompose(errors):
    """Each date has a complete symbol panel and two errors per symbol, short then long."""
    if (errors.ndim != 3 or min(errors.shape) < 1 or errors.shape[2] != 2
            or not np.isfinite(errors).all()):
        raise ValueError("finite date by symbol by action panel required")
    short, long = np.moveaxis(errors, 2, 0)
    total = float(np.square(errors).sum())
    values = dict(total=total, short=float(np.square(short).sum()), long=float(np.square(long).sum()))
    for name, matrix in (("level", long + short), ("direction", long - short)):
        # Orthonormal rotation. One component cancels when comparing the two sides.
        mean = matrix.mean(axis=1, keepdims=True)
        values[name] = float(np.square(matrix).sum()/2)
        values[name + "_shared"] = float(np.square(mean).sum()*matrix.shape[1]/2)
        values[name + "_within"] = float(np.square(matrix-mean).sum()/2)
        np.testing.assert_allclose(values[name], values[name + "_shared"] + values[name + "_within"],
                                   rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([values["level"] + values["direction"], values["short"] + values["long"]],
                               total, rtol=1e-12, atol=1e-12)
    return values


def summarize(records):
    if not records:
        raise ValueError("no forecasts")
    out = {}
    for key in records[0]["model"]:
        model, reference = [sum(r[label][key] for r in records) for label in ("model", "prior")]
        out[key] = dict(sse_saved=reference-model, relative_reduction=1-model/reference if reference else None)
    return out


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("original horizon evaluation required")
    report = json.loads(source.read_bytes())
    session = ROOT / "artifacts/colab" / report["session"]
    if (report["payload"] != PAYLOAD or checksum(session / "acceptance.json") != report["acceptance_sha256"]
            or not report["cleanup_verified"] or report["development_evaluated"] or report["retired_test_access"]):
        raise ValueError("verified frozen training forecasts required")
    data = read_dataset(ROOT / "data/datasets" / PAYLOAD)
    funds = groups(data["rows"])
    spec = protocol()
    records = []
    for key, meta, _, (probe, actual), _ in folds(data):
        path = session / "retrieved/artifacts/horizon" / (key + ".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("model file changed")
        pred, _ = check_horizons(json.loads(path.read_bytes()), meta, probe)
        year, seed = meta["year"], meta["seed"]
        for i, arm in enumerate(spec["arms"]):
            expected = report["cells"][f"{arm}-{seed}"]["yearly"][str(year)]
            if len(actual) != expected["rows"] or len(pred) != expected["predictions"]:
                raise ValueError("forecast support changed")
            columns = slice(2*i, 2*i+2)
            model = (pred[:len(actual), columns]-actual[:, columns]).reshape(-1, len(funds), 2)
            prior = (np.array(meta["prior"])[columns]-actual[:, columns]).reshape(model.shape)
            for group, mask in (("all", slice(None)), ("stock", ~funds), ("etf", funds)):
                result = dict(year=year, seed=seed, arm=arm, group=group,
                              model=decompose(model[:, mask]), prior=decompose(prior[:, mask]))
                if group == "all":
                    for name, metric in (("model", "sse"), ("prior", "prior_sse")):
                        np.testing.assert_allclose(result[name]["total"], expected[metric], atol=1e-12, rtol=1e-12)
                records.append(result)
    summaries = {}
    for arm in spec["arms"]:
        summaries[arm] = {}
        for group in ("all", "stock", "etf"):
            rows = [r for r in records if r["arm"] == arm and r["group"] == group]
            if {(r["year"], r["seed"]) for r in rows} != {
                    (y, s) for y in spec["years"] for s in spec["seeds"]} or len(rows) != 9:
                raise ValueError("complete paired folds required")
            summaries[arm][group] = summarize(rows)
        np.testing.assert_allclose(summaries[arm]["all"]["total"]["relative_reduction"],
                                   report["gates"]["seed_mean"][arm]["skill"], atol=1e-12, rtol=1e-12)
    return dict(evaluation_sha256=EVALUATION, records=records, pooled=summaries, training_performed=False,
                decisions_changed=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "errors.json", (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
