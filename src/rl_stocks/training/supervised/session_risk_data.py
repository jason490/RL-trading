"""Pair both executable loss events and preserve their actual release timestamps."""

from dataclasses import asdict

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.training.supervised import carry_data
from rl_stocks.training.supervised.session_risk_spec import PAYLOAD, PROTOCOL, ROOT, protocol


def labels(payoffs, loss):
    if len(payoffs) != 4 or not np.isfinite(payoffs).all():
        raise ValueError("complete carry outcomes required")
    return [int(x <= -loss) for x in payoffs[:2]]


def build(parent):
    raw = carry_data.validate(parent)
    loss = protocol()["loss"]
    rows = [r[:5]+[labels(r[5], loss)] for r in raw["rows"] if r[5] is not None]
    return dict(protocol=PROTOCOL, fields=raw["fields"], rows=rows)


def validate(data):
    if (digest(data) != PAYLOAD or data["protocol"] != PROTOCOL
            or data["fields"] != list(carry_data.FIELDS)):
        raise ValueError("registered risk payload required")
    return data


def split(rows, year, arm):
    spec = protocol()
    if arm not in spec["arms"] or year not in spec["years"]:
        raise ValueError("unregistered risk fold")
    names = ("volatility_20",) if arm == "volatility" else carry_data.FIELDS

    def features(r):
        return r[4][1:2] if arm == "volatility" else r[4]

    return split_features(rows, year, features, names)


def split_features(rows, year, features, names):
    probe = [r for r in rows if int(r[2][:4]) == year]
    first = min(timestamp(r[1]) for r in probe)
    fit = [r for r in rows if timestamp(r[3]) < first]
    norm = Normalizer.fit(names, [features(r) for r in fit])

    def arrays(part):
        x = np.asarray([norm.transform(features(r), names) for r in part])
        y = np.asarray([r[5] for r in part])
        if y.shape != (len(part), 2) or not np.isin(y, [0, 1]).all():
            raise ValueError("complete paired binary labels required")
        return x, y

    return arrays(fit), arrays(probe), [r[:4] for r in probe], asdict(norm)


def folds(data):
    yield from paired_folds(validate(data)["rows"], protocol())


def paired_folds(rows, spec, names=None):
    for year in spec["years"]:
        for arm in spec["arms"]:
            fit, probe, keys, norm = (split(rows, year, arm) if names is None else
                                      split_features(rows, year, lambda r: r[4], names))
            for seed in spec["seeds"]:
                draws = carry_data.samples(len(fit[0]), seed, spec["replicates"], spec["block"])
                meta = dict(arm=arm, seed=seed, year=year, training_rows=len(fit[0]), probe_rows=len(keys),
                            keys_sha256=digest(keys), samples_sha256=digest(draws.tolist()),
                            normalizer=norm, prior=fit[1].mean(axis=0).tolist())
                yield f"{year}-{arm}-{seed}", meta, fit, probe, draws


if __name__ == "__main__":
    base = ROOT / "data/datasets"
    payload = validate(build(read_dataset(base / protocol()["parent"])))
    write_once(base / PAYLOAD / "dataset.json", canonical(payload))
    print(PAYLOAD, len(payload["rows"]))
