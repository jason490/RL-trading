"""Measure concentration of accepted panel forecast errors without fitting or trading."""

import json

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.panel import check
from rl_stocks.training.supervised.panel import folds, protocol, ROOT, PAYLOAD

STUDY = ROOT / "results/panel-payoffs-2026-12-26"
EVALUATION = "f686722307edb3aa6d7dd3a2f65b2ffa33611b93dfec33f0eaf0a31ee32eea4d"


def sensitivity(model, reference, dates, event, horizon=10):
    """Partition by start offset. Exclude windows touching an event, including the exit open."""
    n = len(model)
    if (model.shape != (n,) or reference.shape != (n,) or len(dates) != n+horizon
            or dates != sorted(set(dates)) or event not in dates or not 1 <= horizon < n
            or not np.isfinite([model, reference]).all() or np.minimum(model, reference).min() < 0):
        raise ValueError("ordered full window and finite squared errors required")
    starts = np.arange(n)

    def score(selected):
        base = reference[selected].sum()
        return dict(rows=int(selected.sum()), reduction=float(1-model[selected].sum()/base) if base else None)

    def exclude(t):
        return (starts > t) | (starts+horizon < t)

    offsets = [score(starts % horizon == i) for i in range(horizon)]
    # Count each window once. For an interior event there are ten holding dates plus an exit date.
    gain = reference-model
    savings = np.convolve(gain, np.ones(horizon+1))
    strongest = int(savings.argmax())
    return dict(full=score(starts >= 0), offsets=offsets, event=event,
                excluding_event=score(exclude(dates.index(event))), strongest_date=dates[strongest],
                excluding_strongest=score(exclude(strongest)), positive_offsets=sum(
                    x["reduction"] is not None and x["reduction"] > 0 for x in offsets))


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("original evaluation required")
    report = json.loads(source.read_bytes())
    spec = protocol()
    session = ROOT / "artifacts/colab" / report["session"]
    data = read_dataset(ROOT / "data/datasets" / PAYLOAD)
    rows = [r for r in data["rows"] if int(r[1][:4]) in spec["years"]]
    dates = [r[1][:10] for r in rows]
    if ([dates[0], dates[-1]] != spec["period"] or [r[2] for r in rows] != [r[1] for r in rows[10:]]+[None]*10):
        raise ValueError("label releases differ from ten-session horizon")
    event = report["gates"]["seed_mean"]["sensitivity"]["ridge"]["worst_date"]
    series = {}
    for key, meta, _, (xp, actual), _ in folds(data):
        path = session / "retrieved/artifacts/panel" / (key + ".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("accepted forecast changed")
        pred, _ = check(json.loads(path.read_bytes()), meta, xp)
        name = f"{meta['arm']}-{meta['seed']}"
        target = report["cells"][name]["yearly"][str(meta["year"])]
        model, reference = [np.square(err[:, 1]-err[:, 0]) for err in
                            (pred[:len(actual)]-actual, np.array(meta["prior"])-actual)]
        np.testing.assert_allclose([model.sum(), reference.sum()], [target["sse"], target["prior_sse"]],
                                   rtol=1e-12, atol=1e-12)
        series.setdefault(name, []).append(np.stack((model, reference)))
    losses = {name: np.concatenate(parts, axis=1) for name, parts in series.items()}
    for arm in spec["arms"]:
        losses[arm + "-mean"] = np.mean([losses[f"{arm}-{s}"] for s in spec["seeds"]], axis=0)
    results = {name: sensitivity(*arr, dates, event) for name, arr in losses.items()}
    return dict(cells=results, evaluation_sha256=EVALUATION, training_performed=False,
                decisions_changed=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "overlap.json", (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
