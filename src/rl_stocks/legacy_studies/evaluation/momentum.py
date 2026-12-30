"""Evaluate the incremental value of EMA/SMI inputs for individual accounts."""

import json

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.horizon_requests import EVALUATION, STUDY
from rl_stocks.evaluation.panel import errors, paired_gate
from rl_stocks.evaluation.peer import replay_cell
from rl_stocks.evaluation.peer_requests import sequences
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_runner import check_horizons
from rl_stocks.training.supervised.momentum_data import folds
from rl_stocks.training.supervised.momentum_spec import protocol


def one_session(pred, choices, actual, prior):
    """Use only the two one-session payoff outputs and their switching decisions."""
    return errors(pred[:, :2], actual[:, :2], np.asarray(prior)[:2]), choices[:, 0]


def evaluate(data, payload, folder):
    return evaluate_indicators(data, payload, folder, protocol(), folds)


def evaluate_swing(data, payload, folder):
    from rl_stocks.training.supervised import swing_data, swing_spec

    return evaluate_indicators(data, payload, folder, swing_spec.protocol(), swing_data.folds)


def evaluate_indicators(data, payload, folder, spec, batches):
    source = STUDY / "evaluation.json"
    if digest(data) != spec["dataset"] or checksum(source) != spec["reference"] or spec["reference"] != EVALUATION:
        raise ValueError("verified one-session control and daily accounts required")
    reference = json.loads(source.read_bytes())
    view = training_window(data, original_panel_only=True)
    episodes = view["episodes"]
    symbols = [e["symbol"] for e in episodes.values()]
    stocks = set(symbols) - set(UNIVERSE)
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    if [dates[0], dates[-1]] != spec["period"] or len(stocks) != 22:
        raise ValueError("original account calendar required")
    tables, yearly, logs, sizes = {}, {}, {}, {}
    for key, meta, _, (xp, actual), _ in batches(payload):
        path = folder / (key + ".json")
        arm = meta.get("arm", "ridge")
        if arm == "ridge" and checksum(path) != reference["model_files"][path.name]:
            raise ValueError("ridge control changed")
        pred, choices = check_horizons(json.loads(path.read_bytes()), meta, xp)
        name, year = f"{arm}-{meta['seed']}", str(meta["year"])
        ids = [r[:3] for r in payload["rows"] if r[2][:4] == year]
        sizes[year] = {k: meta[k] for k in ("training_rows", "probe_rows", "scored_rows")}
        if digest(ids) != meta["keys_sha256"] or sizes[year] != reference["sizes"][year]:
            raise ValueError("matched key order and fold sizes required")
        stats, requests = one_session(pred, choices, actual, meta["prior"])
        yearly.setdefault(name, {})[year] = stats
        table = tables.setdefault(name, {})
        for identity, forecast, sides in zip(ids, pred.tolist(), requests.tolist(), strict=True):
            if tuple(identity) in table:
                raise ValueError("duplicate account decision")
            table[tuple(identity)] = sides
            logs.setdefault(name, []).append((identity[0], forecast[:2], sides))
    cells, flows = {}, {}
    base = {k: [1, 1, 1] for k in next(iter(tables.values()))}
    constant, flows["constant"] = replay_cell(view, base, {}, stocks, dates)
    if constant["paths_sha256"] != reference["constant_long"]["paths_sha256"]:
        raise ValueError("always-long paths changed")
    for arm in spec["arms"]:
        for seed in spec["seeds"]:
            name = f"{arm}-{seed}"
            cell, flows[name] = replay_cell(view, tables[name], yearly[name], stocks, dates)
            if arm == "ridge" and cell["paths_sha256"] != reference["cells"][f"one-{seed}"]["paths_sha256"]:
                raise ValueError("original one-session paths changed")
            cell["sequence"] = sequences(logs[name])
            if cell["sequence"]["requests"] != cell["requests"]:
                raise ValueError("incorrect request state")
            cells[name] = cell
    return dict(cells=cells, sizes=sizes, constant_long=constant, holding_sha256=HOLDING,
                gates=paired_gate(cells, flows, constant, symbols, dates, spec), reference=EVALUATION,
                development_evaluated=False, retired_test_access=False, performance_promotion=False)
