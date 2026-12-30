"""Rolling one- and ten-session net payoffs under the existing execution contract."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rl_stocks.core.contracts import Bar, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.training.supervised.carry_data import samples, split_features
from rl_stocks.training.supervised.horizon_spec import PAYLOAD, PROTOCOL, ROOT, protocol
from rl_stocks.training.supervised.peer import groups, validate as validate_parent


def payoff(bars, atr):
    """Repeat one direction through the horizon, then exit at the next open."""
    if (len(bars) != len(atr)+2 or not atr or bars[-1].session > "2020-12-02"
            or any(a.symbol != b.symbol or a.session >= b.session for a, b in zip(bars, bars[1:]))):
        raise ValueError("ordered training horizon required")
    result = []
    for side in (-1, 1):
        sim = Simulator()
        for i, distance in enumerate(atr):
            sim.advance([side, 1., 1., 1.], bars[i], bars[i+1], distance)
        end = bars[-1]
        sim.portfolio.corporate_action(end)
        if end.split != 1 and sim.protection:
            sim.protection = tuple(v/end.split for v in sim.protection)
        sim.protect(end, gap_only=True)
        sim.trade(0, end.open, end.open_time, "exit_open")
        result.append(sim.portfolio.cash / sim.config.initial_equity - 1)
    return result


def _labels(task):
    key, episode, ids, horizon = task
    if episode["split"] != "train":
        raise ValueError("training scenarios only")
    bars = [Bar(**b) for b in episode["bars"]]
    locations = {b.available_time: i for i, b in enumerate(bars)}
    values = {}
    for decision, execution in ids:
        i = locations[decision]
        if bars[i+1].available_time != execution:
            raise ValueError("misaligned next open")
        stop = i+horizon+1
        if stop < len(bars):
            values[key, decision] = (bars[stop].available_time,
                                     payoff(bars[i:stop+1], episode["atr"][i:i+horizon]))
    return values


def build():
    spec = protocol()
    root = ROOT / "data/datasets"
    rows = validate_parent(read_dataset(root / spec["input"]))["rows"]
    groups(rows)
    data = read_dataset(root / spec["dataset"])
    keys = [r[0] for r in rows[:26]]
    tasks = [(k, data["episodes"][k], [(r[1], r[2]) for r in rows if r[0] == k], spec["sessions"])
             for k in keys]
    del data
    labels = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(_labels, tasks):
            labels.update(result)
    output = []
    for k, decision, execution, _, features, one in rows:
        release, ten = labels.pop((k, decision), (None, None))
        output.append([k, decision, execution, release, features, one[:2]+ten if ten is not None else None])
    if labels or sum(r[5] is None for r in output) != spec["sessions"]*26:
        raise ValueError("unmatched horizon labels")
    return dict(protocol=PROTOCOL, fields=list(NAMES), rows=output)


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL or data["fields"] != list(NAMES):
        raise ValueError("locked holding horizon data required")
    groups(data["rows"])
    return data


def folds(data):
    rows = validate(data)["rows"]
    yield from annual_folds(rows, NAMES, protocol())


def annual_folds(rows, fields, spec):
    for year in spec["years"]:
        fit, probe, keys, norm = split_features(rows, year, fields)
        if len(probe[0])-len(probe[1]) != (spec["sessions"]*26 if year == 2020 else 0):
            raise ValueError("unexpected missing ten-session outcomes")
        for seed in spec["seeds"]:
            draw = samples(len(fit[1]), seed, spec["replicates"], spec["block"])
            meta = dict(year=year, seed=seed, training_rows=len(fit[1]), probe_rows=len(keys),
                        scored_rows=len(probe[1]), keys_sha256=digest(keys), normalizer=norm,
                        samples_sha256=digest(draw.tolist()), prior=np.mean(fit[1], axis=0).tolist())
            yield f"{year}-{seed}", meta, fit, probe, draw


if __name__ == "__main__":
    data = validate(build())
    write_once(ROOT / "data/datasets" / PAYLOAD / "dataset.json", canonical(data))
    print(PAYLOAD, len(data["rows"]))
