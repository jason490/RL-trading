"""Purged five-session downside labels on one complete panel per timestamp."""

from dataclasses import asdict

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.training.supervised.downside_spec import PAYLOAD, PROTOCOL, ROOT, protocol
from rl_stocks.training.supervised.payoff_data import validate as validate_parent


def flat_rows(parent, spec):
    if digest(validate_parent(parent)) != spec["parent"]:
        raise ValueError("original training-only payoff rows required")
    rows = []
    for key, start, first, end, history, features, payoffs in parent["rows"]:
        if history != 0:
            continue
        if any(features[len(NAMES):]):
            raise ValueError("flat inventory required")
        rows.append([key, start, first, end, features[:len(NAMES)], payoffs])
    rows.sort(key=lambda r: (r[1], r[0]))
    return rows


def build(parent):
    spec = protocol()
    rows = flat_rows(parent, spec)
    for row in rows:
        row[5] = [int(x <= -spec["loss"]) for x in row[5]]
    return dict(protocol=PROTOCOL, fields=list(NAMES), rows=rows)


def validate(payload):
    if digest(payload) != PAYLOAD or payload["protocol"] != PROTOCOL or payload["fields"] != list(NAMES):
        raise ValueError("approved downside payload required")
    return payload


def fields(arm):
    if arm == "volatility":
        return ("volatility_20",)
    if arm == "daily":
        return NAMES
    raise ValueError("unknown risk arm")


def select(row, arm):
    if len(row) != len(NAMES):
        raise ValueError("ordered daily inputs required")
    return [row[NAMES.index(name)] for name in fields(arm)]


def panel(rows, size=26):
    symbols = {r[0] for r in rows}
    if len(symbols) != size or len(rows) % size:
        raise ValueError("complete risk panel required")
    previous = None
    for i in range(0, len(rows), size):
        group = rows[i:i + size]
        start, first, end = group[0][1:4]
        if (any(r[1:4] != group[0][1:4] for r in group) or {r[0] for r in group} != symbols
                or not start[:10] < first <= end[:10] <= "2020-12-02"
                or timestamp(start) >= timestamp(end) or (previous and timestamp(start) < previous)):
            raise ValueError("aligned nonoverlapping training dates required")
        previous = timestamp(end)


def panel_split(rows, year, arm):
    if year not in protocol()["years"]:
        raise ValueError("fixed risk fold required")
    probe = [r for r in rows if int(r[2][:4]) == year]
    first = min(timestamp(r[1]) for r in probe)
    fit = [r for r in rows if timestamp(r[3]) < first]
    names = fields(arm)
    norm = Normalizer.fit(names, [select(r[4], arm) for r in fit])

    def arrays(part):
        x = np.asarray([norm.transform(select(r[4], arm), names) for r in part])
        y = np.asarray([r[5] for r in part])
        if y.shape != (len(part), 2) or not np.isfinite(y).all():
            raise ValueError("paired finite targets required")
        return x, y

    return arrays(fit), arrays(probe), [r[:4] for r in probe], asdict(norm)


def split(rows, year, arm):
    fit, probe, keys, norm = panel_split(rows, year, arm)
    if any(not np.isin(y, [0, 1]).all() for _, y in (fit, probe)):
        raise ValueError("paired binary loss labels required")
    return fit, probe, keys, norm


def draws(count, seed, repeats, size=26):
    if count % size or count < size:
        raise ValueError("complete date clusters required")
    dates = np.random.default_rng(seed).integers(count // size, size=(repeats, count // size))
    return (dates[:, :, None] * size + np.arange(size)).reshape(repeats, count)


def folds(payload):
    rows = validate(payload)["rows"]
    panel(rows)
    spec = protocol()
    for year in spec["years"]:
        for arm in spec["arms"]:
            fit, probe, keys, norm = split(rows, year, arm)
            for seed in spec["seeds"]:
                samples = draws(len(fit[0]), seed, spec["replicates"])
                meta = dict(arm=arm, year=year, seed=seed, training_rows=len(fit[0]),
                            probe_rows=len(keys), normalizer=norm, keys_sha256=digest(keys),
                            samples_sha256=digest(samples.tolist()), prior=fit[1].mean(axis=0).tolist())
                yield f"{year}-{arm}-{seed}", meta, fit, probe, samples


def main():
    root = ROOT / "data/datasets"
    payload = validate(build(read_dataset(root / protocol()["parent"])))
    panel(payload["rows"])
    write_once(root / PAYLOAD / "dataset.json", canonical(payload))
    print(PAYLOAD, len(payload["rows"]))


if __name__ == "__main__":
    main()
