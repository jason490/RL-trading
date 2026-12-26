"""Immutable daily EMA/SMI study identities available before dependency setup."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import horizon_spec

ROOT = horizon_spec.ROOT
PROTOCOL = "d8c46cce8fd2098fa04c452f086b5a3e302b37726a1bef43f7933534e9775e12"
PAYLOAD = "ad6eca90415752374b7066674a1a4637b54ec368cd114ab0f9065c3f4c64cccc"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/ema_smi.json").read_bytes())
    shared = horizon_spec.protocol()
    if (digest(spec) != PROTOCOL or spec["input"] != horizon_spec.PAYLOAD
            or spec["payload"] != PAYLOAD or any(spec[k] != shared[k] for k in (
                "dataset", "period", "years", "seeds", "replicates", "sessions", "block",
                "ridge", "margin", "minimum_seeds", "minimum_years", "tolerance"))):
        raise ValueError("fixed EMA/SMI comparison required")
    return spec
