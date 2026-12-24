"""Measure the cost of declining long exposure on frozen training-history paths."""

from collections import defaultdict
from copy import copy
from dataclasses import replace
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, digest
from rl_stocks.data.generation.datasets import normalizer_from, read_dataset
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.downside import positions, predict
from rl_stocks.training.supervised.downside_data import fields, folds, select
from rl_stocks.training.supervised.downside_runner import check_record
from rl_stocks.training.supervised.downside_spec import PAYLOAD, PROTOCOL, ROOT, protocol
from rl_stocks.training.supervised.payoff_data import advance
from rl_stocks.training.supervised.payoff_spec import HORIZON


def outcomes(returns, loss):
    """Positive values favor the long alternative over the actual request."""
    return dict(blocks=len(returns), missed_gains=sum(v > 0 for v in returns),
                avoided_large_losses=sum(v <= -loss for v in returns),
                mean_long_advantage=mean(returns) if returns else None)


def audit_paths(view, choices, final, cell):
    results = defaultdict(list)
    matched = set()
    terminal = []
    arm, norm, weights = final
    for key, ep in view["episodes"].items():
        bars = [Bar(**b) for b in ep["bars"]]
        sim = Simulator()
        for i in range(0, len(bars) - 1, HORIZON):
            length = min(HORIZON, len(bars) - 1 - i)
            if length < HORIZON:
                x = norm.transform(select(ep["features"][i], arm), fields(arm))
                side = int(positions(predict(weights, [x]))[0])
            else:
                identity = (key, bars[i].available_time, bars[i+1].session, bars[i+length].available_time)
                side = choices[identity]
                matched.add(identity)
            flagged = length == HORIZON and side != 1
            if flagged:
                alternative = copy(sim)
                alternative.portfolio = replace(sim.portfolio, events=[])
                initial = sim.portfolio.equity(bars[i].close)
                long = advance(alternative, bars, ep["atr"], i, 1)[-1]["equity"]
            actual = advance(sim, bars, ep["atr"], i, side, length)[-1]["equity"]
            if flagged:
                results[bars[i+1].session[:7]].append((long - actual) / initial)
        terminal.append(actual / sim.config.initial_equity - 1)
    values = [v for group in results.values() for v in group]
    if matched != set(choices) or len(values) != sum(y["high_risk"] for y in cell["yearly"].values()):
        raise ValueError("incomplete downside audit")
    np.testing.assert_allclose(mean(terminal), cell["score"], rtol=0, atol=1e-12)
    loss = protocol()["loss"]
    return dict(total=outcomes(values, loss), by_entry_month={k: outcomes(v, loss) for k, v in results.items()})


def diagnose(study, session):
    path = study / "evaluation.json"
    report = json.loads(path.read_bytes())
    if (report["protocol_sha256"] != PROTOCOL or report["payload"] != PAYLOAD
            or report["session"] != session.name or not report["cleanup_verified"]
            or report["acceptance_sha256"] != checksum(session / "acceptance.json")
            or report["gates"]["passed"] or report["retired_test_access"] or report["development_evaluated"]):
        raise ValueError("completed failed downside study required")
    base = ROOT / "data/datasets"
    payload = read_dataset(base / PAYLOAD)
    view = training_window(read_dataset(base / protocol()["dataset"]), original_panel_only=True)
    choices, final = defaultdict(dict), {}
    for key, meta, _, (xp, _), _ in folds(payload):
        file = session / "retrieved/artifacts/downside" / (key + ".json")
        if checksum(file) != report["model_files"][file.name]:
            raise ValueError("accepted model changed")
        model = json.loads(file.read_bytes())
        identities = [tuple(r[:4]) for r in payload["rows"] if int(r[2][:4]) == meta["year"]]
        if digest(identities) != meta["keys_sha256"]:
            raise ValueError("forecast mismatch")
        group = f"{meta['arm']}-{meta['seed']}"
        sides = positions(check_record(model, meta, xp)).tolist()
        choices[group].update(zip(identities, sides, strict=True))
        final[group] = meta["arm"], normalizer_from(meta["normalizer"]), model["weights"]
    cells = {k: audit_paths(view, choices[k], final[k], v) for k, v in report["cells"].items()}
    return dict(evaluation_sha256=checksum(path), cells=cells, fitting=False,
                development_evaluated=False, retired_test_access=False, prediction_changes=False)
