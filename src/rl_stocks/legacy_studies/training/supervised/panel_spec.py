"""Immutable daily panel experiment identities for the dependency-free bootstrap."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import horizon_spec

ROOT = horizon_spec.ROOT
PROTOCOL = "47864abe991d09a808d9cbcde13b2f2144b3a6121f95d040c26dba47f82d4bad"
PAYLOAD = "0bad98a8e45b49e182b922ebc0844364796c1adc7e178e496688d4895fb035ca"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/panel_payoffs.json").read_bytes())
    shared = horizon_spec.protocol()
    if digest(spec) != PROTOCOL or spec["input"] != horizon_spec.PAYLOAD or any(
            spec[k] != shared[k] for k in ("dataset", "period", "years", "seeds", "replicates", "block",
                                         "ridge", "margin", "minimum_seeds", "minimum_years", "tolerance")):
        raise ValueError("fixed panel comparison required")
    return spec
