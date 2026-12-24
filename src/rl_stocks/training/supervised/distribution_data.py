"""Purged folds and train-only class frequencies and values."""

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.training.supervised.distribution_spec import PAYLOAD, PROTOCOL, ROOT, protocol
from rl_stocks.training.supervised.downside_data import draws, flat_rows, panel, panel_split


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL or data["fields"] != list(NAMES):
        raise ValueError("fixed distribution payload required")
    return data


def classes(payoffs, tail):
    if payoffs.ndim != 2 or payoffs.shape[1] != 2 or not np.isfinite(payoffs).all() or not tail > 0:
        raise ValueError("finite paired payoffs and positive tail required")
    return np.where(payoffs <= -tail, 0, np.where(payoffs >= tail, 2, 1))


def training_statistics(payoffs, labels):
    membership = np.eye(3)[labels]
    counts = membership.sum(axis=0)
    if not (counts > 0).all():
        raise ValueError("both tails and middle required per side")
    values = (membership * payoffs[:, :, None]).sum(axis=0) / counts
    return dict(prior=(counts / len(payoffs)).tolist(), values=values.tolist())


def folds(payload):
    spec = protocol()
    rows = validate(payload)["rows"]
    panel(rows)
    for year in spec["years"]:
        for arm in spec["arms"]:
            (x, returns), (xp, future), keys, norm = panel_split(rows, year, arm)
            y = classes(returns, spec["tail"])
            yp = classes(future, spec["tail"])
            stats = training_statistics(returns, y)
            for seed in spec["seeds"]:
                samples = draws(len(x), seed, spec["replicates"])
                meta = dict(arm=arm, year=year, seed=seed, training_rows=len(x), probe_rows=len(keys),
                            normalizer=norm, keys_sha256=digest(keys), samples_sha256=digest(samples.tolist()),
                            **stats)
                yield f"{year}-{arm}-{seed}", meta, (x, y), (xp, yp), samples


def main():
    spec = protocol()
    root = ROOT / "data/datasets"
    rows = flat_rows(read_dataset(root / spec["parent"]), spec)
    panel(rows)
    data = validate(dict(protocol=PROTOCOL, fields=list(NAMES), rows=rows))
    write_once(root / PAYLOAD / "dataset.json", canonical(data))
    print(PAYLOAD, len(rows))


if __name__ == "__main__":
    main()
