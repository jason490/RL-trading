"""Immutable robust panel experiment identities for the dependency-free bootstrap."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import panel_spec

ROOT = panel_spec.ROOT
PROTOCOL = "0c2228bb6e07bdef6a2c01616a32979b1ba2fddbaa74c3e63eaad6aaf6e816d4"
PAYLOAD = "cd921abe9febf3ea48f55fd8bc58ae589d3f162cf9d616506be64d0daef4bafd"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/robust_panel.json").read_bytes())
    shared = panel_spec.protocol()
    if digest(spec) != PROTOCOL or spec["input"] != panel_spec.PAYLOAD or any(
            spec[k] != shared[k] for k in ("dataset", "period", "years", "seeds", "replicates", "block",
                                         "ridge", "margin", "minimum_seeds", "minimum_years", "tolerance")):
        raise ValueError("fixed robust comparison required")
    return spec


def matched_payload(parent):
    """Bind the earlier panel to the new study without changing any observations."""
    spec = protocol()
    if digest(parent) != spec["input"] or parent["protocol"] != panel_spec.PROTOCOL:
        raise ValueError("unchanged panel source required")
    data = dict(parent, protocol=PROTOCOL)
    if digest(data) != PAYLOAD:
        raise ValueError("fixed robust study payload required")
    return data


def preflight():
    from hashlib import sha256

    spec = protocol()
    evidence = ROOT / "results/panel-payoffs-2026-12-26"
    for name, field in (("overlap", "evidence_sha256"), ("evaluation", "reference")):
        if sha256((evidence / f"{name}.json").read_bytes()).hexdigest() != spec[field]:
            raise ValueError("panel evidence changed")
    path = ROOT / "data/datasets" / spec["input"] / "dataset.json"
    return matched_payload(json.loads(path.read_bytes()))


if __name__ == "__main__":
    data = preflight()
    print(PAYLOAD, len(data["rows"]))
