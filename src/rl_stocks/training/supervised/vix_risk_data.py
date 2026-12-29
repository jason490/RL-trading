"""Align previously audited VIX inputs to paired risk labels on training dates."""

import json

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.features.volatility_context import NAMES, context
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import session_risk_data as parent
from rl_stocks.training.supervised import vix_risk_spec as study

FIELDS = ("volatility_20", *NAMES)


def transform(rows, observations):
    times = {}
    for _, decision, entry, exit_time, _, _ in rows:
        day = decision[:10]
        if (times.setdefault(day, decision) != decision
                or not day < entry[:10] < exit_time[:10] <= "2020-12-02"):
            raise ValueError("matched training-only decision calendar required")
    joined = context(observations, sorted(times), decision_times=times)
    if any(not x["ready"] or x["source_session"] >= day for day, x in joined.items()):
        raise ValueError("complete lagged VIX observations required")
    return [r[:4]+[[r[4][1], *joined[r[1][:10]]["values"]], r[5]] for r in rows]


def build():
    spec = study.protocol()
    source = study.ROOT / "data/context/vix" / spec["source"] / "snapshot.json"
    if checksum(source) != spec["source"] or list(FIELDS) != spec["features"]:
        raise ValueError("changed VIX source or schema")
    base = read_dataset(study.ROOT / "data/datasets" / spec["risk_payload"])
    rows = parent.validate(base)["rows"]
    # Retain no post-training observations in the derived data or the remote job.
    prices = [r for r in json.loads(source.read_bytes())["rows"] if r["session"] <= rows[-1][1][:10]]
    return dict(protocol=study.PROTOCOL, fields=list(FIELDS), rows=transform(rows, prices))


def validate(data):
    if (digest(data) != study.PAYLOAD or data["protocol"] != study.PROTOCOL
            or data["fields"] != list(FIELDS)):
        raise ValueError("locked VIX risk payload required")
    return data


def folds(data):
    yield from parent.paired_folds(validate(data)["rows"], study.protocol(), FIELDS)


if __name__ == "__main__":
    data = validate(build())
    write_once(study.ROOT / "data/datasets" / study.PAYLOAD / "dataset.json", canonical(data))
    print(study.PAYLOAD, len(data["rows"]), len({r[1] for r in data["rows"]}))
