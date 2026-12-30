"""Fixed peer-relative and absolute payoff study on same-time daily panels."""

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.training.supervised.carry_data import samples, split, validate as validate_parent
from rl_stocks.training.supervised.peer_spec import PAYLOAD, PROTOCOL, ROOT, protocol


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL or data["fields"] != list(NAMES):
        raise ValueError("locked peer data required")
    return data


def build():
    parent = validate_parent(read_dataset(ROOT / "data/datasets" / protocol()["input"]))
    rows = [[a, b, c, release, x[:len(NAMES)], y] for a, b, c, release, x, y in parent["rows"]]
    return validate(dict(protocol=PROTOCOL, fields=parent["fields"][:len(NAMES)], rows=rows))


def groups(rows):
    if len(rows) < 26 or len(rows) % 26:
        raise ValueError("complete panels required")
    keys = [r[0] for r in rows[:26]]
    if keys != sorted(set(keys)) or len(set(keys)) != 26:
        raise ValueError("26 unique ordered accounts required")
    funds = np.array([k in {f"{s}-train-0" for s in UNIVERSE} for k in keys])
    if funds.sum() != 4:
        raise ValueError("all four ETF accounts required")
    previous = ""
    for start in range(0, len(rows), 26):
        panel = rows[start:start+26]
        if (any(r[0] != k or r[1:4] != panel[0][1:4] for r, k in zip(panel, keys, strict=True))
                or not previous < panel[0][1] < panel[0][2]):
            raise ValueError("ordered simultaneous panels required")
        previous = panel[0][1]
    return funds


def relative(values, funds):
    """Center only over contemporaneous peers. Returns a copy for each fold."""
    if values.ndim != 2 or len(values) % len(funds) or not np.isfinite(values).all():
        raise ValueError("aligned finite panel required")
    cube = np.array(values, dtype=float, copy=True).reshape(-1, len(funds), values.shape[1])
    for mask in (funds, ~funds):
        cube[:, mask] -= cube[:, mask].mean(axis=1, keepdims=True)
    return cube.reshape(values.shape)


def folds(data):
    rows = validate(data)["rows"]
    spec = protocol()
    funds = groups(rows)
    for year in spec["years"]:
        (x, y), (xp, yp), keys, norm = split(rows, year, "daily")
        if len(x) != len(y) or len(xp) - len(yp) != (26 if year == 2020 else 0):
            raise ValueError("unexpected missing peer labels")
        for arm in spec["arms"]:
            train, probe, targets = x, xp, y
            if arm == "peer":
                train, probe, targets = (relative(values, funds) for values in (x, xp, y))
            for seed in spec["seeds"]:
                draw = samples(len(y), seed, spec["replicates"], spec["block"])
                offsets = [y[idx].mean(axis=0).tolist() for idx in draw] if arm == "peer" else None
                meta = dict(year=year, arm=arm, seed=seed, training_rows=len(y), probe_rows=len(keys),
                            scored_rows=len(yp), keys_sha256=digest(keys), normalizer=norm,
                            samples_sha256=digest(draw.tolist()), prior=y.mean(axis=0).tolist(),
                            offsets=offsets)
                yield f"{year}-{arm}-{seed}", meta, (train, targets), (probe, yp), draw


if __name__ == "__main__":
    data = build()
    write_once(ROOT / "data/datasets" / PAYLOAD / "dataset.json", canonical(data))
    print(PAYLOAD, len(data["rows"]))
