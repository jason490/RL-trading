"""Score frozen multiclass forecasts, matched continuous accounts and missed upside."""

import json

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.data.generation.datasets import normalizer_from
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.downside import gate, replay
from rl_stocks.evaluation.downside_audit import audit_paths
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.models.payoff_distribution import positions, predict, summarize
from rl_stocks.training.supervised.distribution_data import folds
from rl_stocks.training.supervised.distribution_runner import check_record
from rl_stocks.training.supervised.distribution_spec import protocol
from rl_stocks.training.supervised.downside_data import fields, select


def score(y, summary, prior):
    truth = np.eye(3)[y]
    p = summary["probabilities"]
    side = positions(summary)
    high = side != 1
    errors = np.square(p - truth)
    return dict(rows=len(y), counts=truth.sum(axis=0).astype(int).tolist(),
                sse=float(errors.sum()), prior_sse=float(np.square(prior - truth).sum()),
                class_sse=errors.sum(axis=0).tolist(), high_risk=int(high.sum()),
                skipped_long_losses=int((high & (y[:, 1] == 0)).sum()),
                skipped_long_gains=int((high & (y[:, 1] == 2)).sum()),
                short_requests=int((side == -1).sum()),
                short_gains=int(((side == -1) & (y[:, 0] == 2)).sum()),
                short_losses=int(((side == -1) & (y[:, 0] == 0)).sum()))


def final_direction(model, features):
    meta = model["metadata"]
    arm = meta["arm"]
    norm = normalizer_from(meta["normalizer"])
    x = norm.transform(select(features, arm), fields(arm))
    return int(positions(summarize(predict(model["weights"], [x]), meta["values"]))[0])


def evaluate(data, payload, folder):
    spec = protocol()
    if digest(data) != spec["dataset"]:
        raise ValueError("original daily source required")
    view = training_window(data, original_panel_only=True)
    stocks = set(data["manifest"]["evaluation_symbols"]) - set(UNIVERSE)
    forecasts, yearly, final = {}, {}, {}
    for key, meta, _, (xp, y), _ in folds(payload):
        model = json.loads((folder / (key + ".json")).read_bytes())
        summary = check_record(model, meta, xp)
        year = str(meta["year"])
        group = f"{meta['arm']}-{meta['seed']}"
        keys = [r[:4] for r in payload["rows"] if r[2][:4] == year]
        if digest(keys) != meta["keys_sha256"]:
            raise ValueError("distribution fold identity mismatch")
        decisions = forecasts.setdefault(group, {})
        for identity, side in zip(keys, positions(summary).tolist(), strict=True):
            if tuple(identity) in decisions:
                raise ValueError("duplicate decision")
            decisions[tuple(identity)] = side
        yearly.setdefault(group, {})[year] = score(y, summary, np.asarray(meta["prior"]))
        if meta["year"] == spec["years"][-1]:
            final[group] = model
    constant = replay(view, stocks, {})
    cells = {}
    for group, choices in forecasts.items():
        result = replay(view, stocks, choices, final[group], decide=final_direction, label="distribution")
        result["yearly"] = yearly[group]
        result["alternative"] = audit_paths(view, choices, final[group], result, decide=final_direction)
        cells[group] = result
    return dict(cells=cells, constant_long=constant, gates=gate(cells, constant, spec=spec),
                holding_sha256=HOLDING, development_evaluated=False, retired_test_access=False,
                performance_promotion=False)
