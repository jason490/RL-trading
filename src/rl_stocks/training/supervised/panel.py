"""One causal feature vector and two average executable payoffs for each date."""

from dataclasses import asdict

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.training.supervised.carry_data import samples
from rl_stocks.training.supervised.horizon import validate as validate_parent
from rl_stocks.training.supervised.panel_spec import PAYLOAD, PROTOCOL, ROOT, protocol
from rl_stocks.training.supervised.peer import groups

FIELDS = tuple("panel_mean_" + name for name in NAMES)


def aggregate(rows):
    groups(rows)
    result = []
    for i in range(0, len(rows), 26):
        panel = rows[i:i+26]
        decision, execution, release = panel[0][1:4]
        if release and timestamp(release) <= timestamp(execution):
            raise ValueError("outcomes must follow execution")
        x = np.array([r[4] for r in panel])
        if x.shape != (26, 7) or not np.isfinite(x).all():
            raise ValueError("seven complete indicators per account required")
        target = None
        if release:
            y = np.array([r[5] for r in panel])
            if y.shape != (26, 4) or not np.isfinite(y).all():
                raise ValueError("all paired outcomes required")
            target = y[:, 2:].mean(axis=0).tolist()
        elif any(r[5] is not None for r in panel):
            raise ValueError("unreleased label")
        result.append([decision, execution, release, x.mean(axis=0).tolist(), target])
    return result


def build():
    data = validate_parent(read_dataset(ROOT / "data/datasets" / protocol()["input"]))
    return dict(protocol=PROTOCOL, fields=list(FIELDS), accounts=[r[0] for r in data["rows"][:26]],
                rows=aggregate(data["rows"]))


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL or data["fields"] != list(FIELDS):
        raise ValueError("locked panel payload required")
    return data


def split(rows, year):
    probe = [r for r in rows if int(r[1][:4]) == year]
    first = min(timestamp(r[0]) for r in probe)
    train = [r for r in rows if r[2] and timestamp(r[2]) < first]
    norm = Normalizer.fit(FIELDS, [r[3] for r in train])

    def arrays(part):
        x = np.asarray([norm.transform(r[3], FIELDS) for r in part])
        y = np.asarray([r[4] for r in part if r[4] is not None])
        if y.shape != (len(y), 2) or any(r[4] is not None for r in part[len(y):]):
            raise ValueError("only terminal outcomes may be missing")
        return x, y

    return arrays(train), arrays(probe), [r[:2] for r in probe], asdict(norm)


def folds(data):
    yield from annual_folds(validate(data)["rows"], protocol())


def annual_folds(rows, spec):
    for year in spec["years"]:
        fit, probe, keys, norm = split(rows, year)
        if len(probe[0])-len(probe[1]) != (10 if year == 2020 else 0):
            raise ValueError("unexpected terminal outcomes")
        for seed in spec["seeds"]:
            draws = samples(len(fit[1]), seed, spec["replicates"], spec["block"], size=1)
            for arm in spec["arms"]:
                meta = dict(year=year, seed=seed, arm=arm, keys_sha256=digest(keys), training_dates=len(fit[0]),
                            probe_dates=len(keys), scored_dates=len(probe[1]), normalizer=norm,
                            samples_sha256=digest(draws.tolist()), prior=fit[1].mean(axis=0).tolist())
                yield f"{year}-{arm}-{seed}", meta, fit, probe, draws


if __name__ == "__main__":
    data = validate(build())
    write_once(ROOT / "data/datasets" / PAYLOAD / "dataset.json", canonical(data))
    print(PAYLOAD, len(data["rows"]))
