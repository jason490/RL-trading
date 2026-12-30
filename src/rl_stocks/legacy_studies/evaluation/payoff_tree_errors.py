"""Explain saved spread errors by common movement and instrument differences."""

import json

import numpy as np

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation import payoff_trees as evaluation
from rl_stocks.training.supervised import payoff_trees_spec as study
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum

ROOT = study.ROOT
REPORT = ROOT / "results/payoff-trees-2026-12-28/evaluation.json"
REFERENCE = "58a1724eff7ba5251156a75928bd023a61edbdbb93ad3b6d1f7a1988832950ed"


def decompose(actual, prior, forecast):
    """Use equally weighted dates and instruments. No fitted scale or threshold."""
    if (actual.ndim != 2 or min(actual.shape) < 1 or actual.shape != forecast.shape
            or not np.isfinite(actual).all() or not np.isfinite(forecast).all()
            or not np.isfinite(prior)):
        raise ValueError("finite paired date by symbol matrices required")

    def component(y, p):
        return dict(history_sse=float(np.square(y).sum()), movement=float(np.square(p).sum()),
                    alignment=float(2*(p*y).sum()), model_sse=float(np.square(y-p).sum()))

    y, p = actual-prior, forecast-prior
    common_y, common_p = (np.broadcast_to(a.mean(axis=1, keepdims=True), a.shape) for a in (y, p))
    result = dict(common=component(common_y, common_p),
                  within=component(y-common_y, p-common_p), total=component(y, p))
    for metric, value in result["total"].items():
        np.testing.assert_allclose(result["common"][metric]+result["within"][metric], value,
                                   rtol=1e-11, atol=1e-12)
    return result


def panel(rows, members):
    """Return one complete chronological cross-section per entry and scheduled exit."""
    groups = {}
    for i, (key, _, entry, exit_day, *_) in enumerate(rows):
        pair = (entry[:10], exit_day[:10])
        if not pair[0] < pair[1] <= "2020-12-02" or key not in members:
            raise ValueError("training intervals and original members required")
        batch = groups.setdefault(pair, {})
        if key in batch:
            raise ValueError("duplicate instrument")
        batch[key] = i
    if (not groups or list(groups) != sorted(groups) or len({t[0] for t in groups}) != len(groups)
            or any(set(group) != members for group in groups.values())):
        raise ValueError("complete matched calendar required")
    return list(groups), np.array([[v[k] for k in sorted(members)] for v in groups.values()])


def audit():
    spec = study.protocol()
    if checksum(REPORT) != REFERENCE:
        raise ValueError("registered payoff result required")
    report = json.loads(REPORT.read_bytes())
    previous, archive = evaluation.controls()
    root = ROOT / "data/datasets"
    payload = read_dataset(root / study.PAYLOAD)
    episodes = training_window(read_dataset(root / spec["dataset"]), original_panel_only=True)["episodes"]
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/payoff_trees"
    stocks = [episodes[k]["symbol"] not in UNIVERSE for k in sorted(episodes)]
    if len(episodes) != 26 or sum(stocks) != 22:
        raise ValueError("original panel required")
    cells = {}
    for name, meta, _, (xp, y), _ in evaluation.folds(payload):
        rows = [r for r in payload["rows"] if r[5] is not None and int(r[2][:4]) == meta["year"]]
        dates, ids = panel(rows, set(episodes))
        file = name+".json"
        if (checksum(folder/file) != report["model_files"][file]
                or checksum(archive/file) != previous["model_files"][file]):
            raise ValueError("changed model")
        p = evaluation.check_record(json.loads((folder/file).read_bytes()), meta, xp)[:len(y)]
        ridge = evaluation.verify_ridge(json.loads((archive/file).read_bytes()), meta, xp)[0]
        target = evaluation.spread(y)
        prior = meta["prior"][1]-meta["prior"][0]
        outside = np.asarray([all(d[:7] != "2020-03" for d in pair) for pair in dates])
        selected = {"all": ids, "stocks": ids[:, stocks], "outside_march": ids[outside]}
        cell = {}
        for method, pred in (("ridge", evaluation.spread(ridge[:len(y)])), ("trees", p)):
            cell[method] = {k: decompose(target[idx], prior, pred[idx]) for k, idx in selected.items()}
            stats = cell[method]["all"]["total"]
            for key, metric in ((method, "model_sse"), ("prior", "history_sse")):
                expected = report["cells"][name]["scores"][key]["mse"]
                np.testing.assert_allclose(stats[metric]/len(y), expected, atol=1e-14, rtol=0)
        cells[name] = dict(methods=cell, dates=len(dates), outside_march=int(outside.sum()))
    if set(cells) != set(report["cells"]):
        raise ValueError("all accepted fits required")
    return dict(reference=REFERENCE, cells=cells, training_performed=False,
                retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    write_once(REPORT.with_name("components.json"),
               (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
