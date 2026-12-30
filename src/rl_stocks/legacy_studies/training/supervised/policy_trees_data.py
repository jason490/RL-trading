"""Causal counterfactual action labels and expanding policy-tree folds."""

from dataclasses import asdict
from math import log

import numpy as np

from rl_stocks.core.contracts import Bar, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.training.supervised import carry_data as carry
from rl_stocks.training.supervised import policy_trees_spec as study


def cycle(sim, bars, atr, start, steps, action, *, trace=None):
    """Start flat, keep the action while invested, then wait for the next anchor."""
    if sim.portfolio.quantity or not 1 <= steps <= sim.config.max_holding:
        raise ValueError("a flat start and a bounded cycle are required")
    for i in range(start, start + steps):
        request = action if i == start or sim.portfolio.quantity else (0., 0., 0., 0.)
        row = sim.advance(request, bars[i], bars[i+1], atr[i])
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops the comparison")
        if trace is not None:
            row["session"] = bars[i+1].session
            trace.append(row)
        elif not sim.portfolio.quantity:
            break  # Cash has zero return for the rest of the block.
    if steps == sim.config.max_holding and sim.portfolio.quantity:
        raise ValueError("incomplete position exit")
    return row["equity"]


def anchors(rows, first, size):
    indices = [i for i, row in enumerate(rows) if row[2][:10] == first]
    if len(indices) != 1 or size < 1:
        raise ValueError("one fixed anchor required per calendar")
    return range(indices[0] % size, len(rows), size)


def build(data, features):
    spec = study.protocol()
    config = SimulationConfig(**spec["simulation"])
    arms = study.menu(spec)
    source = carry.validate(features)["rows"]
    if digest(data) != spec["dataset"] or config.max_holding != spec["sessions"]:
        raise ValueError("registered simulation and data required")
    keys = sorted({r[0] for r in source})
    panel = {key: data["episodes"][key] for key in keys}
    if (len(keys) != 26 or any(e["split"] != "train" for e in panel.values())
            or {e["symbol"] for e in panel.values()} != set(data["manifest"]["evaluation_symbols"])):
        raise ValueError("original training panel required")
    paths = {k: [Bar(**b) for b in e["bars"]] for k, e in panel.items()}
    calendar = source[::len(keys)]
    first_path = paths[keys[0]]
    start = next(i for i, b in enumerate(first_path) if b.available_time == calendar[0][1])
    dates = [b.available_time for b in first_path[start:]]
    if (dates[-1][:10] != spec["period"][1] or dates[:-1] != [r[1] for r in calendar]
            or dates[1:] != [r[2] for r in calendar] or any(
                [b.available_time for b in path[start:]] != dates for path in paths.values())):
        raise ValueError("unmatched availability calendar")
    rows = []
    steps = config.max_holding
    for j in anchors(calendar, spec["period"][0], steps):
        block = source[j*len(keys):(j+1)*len(keys)]
        if [r[0] for r in block] != keys:
            raise ValueError("incomplete feature date")
        for key, decision, execution, _, x, _ in block:
            release = outcomes = None
            if j + steps < len(dates):
                release = dates[j+steps]
                outcomes = [log(cycle(Simulator(config), paths[key], panel[key]["atr"],
                                      start+j, steps, arm) / config.initial_equity) for arm in arms]
            rows.append([key, decision, execution, release, x, outcomes])
    return dict(protocol=study.PROTOCOL, fields=list(carry.FIELDS), actions=arms, rows=rows)


def validate(data):
    if (digest(data) != study.PAYLOAD or data["protocol"] != study.PROTOCOL
            or data["fields"] != list(carry.FIELDS)
            or canonical(data["actions"]) != canonical(study.menu(study.protocol()))):
        raise ValueError("locked action-payoff payload required")
    return data


def split(rows, year, width):
    probe = [r for r in rows if int(r[2][:4]) == year]
    first = min(timestamp(r[1]) for r in probe)
    fit = [r for r in rows if r[3] is not None and timestamp(r[3]) < first]
    norm = Normalizer.fit(carry.FIELDS, [r[4] for r in fit])

    def arrays(part):
        x = np.asarray([norm.transform(r[4], carry.FIELDS) for r in part])
        y = np.asarray([r[5] for r in part if r[5] is not None])
        if (y.shape != (len(y), width) or any(r[5] is not None for r in part[len(y):])
                or not np.isfinite(y).all() or not np.isfinite(x).all() or np.any(y[:, 0])):
            raise ValueError("finite action payoffs, cash zero and only terminal censoring required")
        return x, y

    return arrays(fit), arrays(probe), [r[:3] for r in probe], asdict(norm)


def folds(data):
    rows = validate(data)["rows"]
    spec = study.protocol()
    for year in spec["years"]:
        fit, probe, keys, norm = split(rows, year, len(data["actions"]))
        for seed in spec["seeds"]:
            indices = carry.samples(len(fit[0]), seed, spec["replicates"], spec["block"])
            meta = dict(year=year, seed=seed, training_rows=len(fit[0]), probe_rows=len(keys),
                        scored_rows=len(probe[1]), keys_sha256=digest(keys), normalizer=norm,
                        samples_sha256=digest(indices.tolist()), actions=data["actions"])
            yield f"{year}-policy-{seed}", meta, fit, probe, indices


if __name__ == "__main__":
    root = study.ROOT / "data/datasets"
    spec = study.protocol()
    raw = build(read_dataset(root / spec["dataset"]), read_dataset(root / spec["input_features"]))
    print(digest(raw), len(raw["rows"]), flush=True)
    write_once(root / study.PAYLOAD / "dataset.json", canonical(validate(raw)))
