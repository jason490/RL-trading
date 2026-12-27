"""Immutable daily SwingTrend study identities available before dependency setup."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import horizon_spec

ROOT = horizon_spec.ROOT
PROTOCOL = "7bcd3e55ada3272b5b93ac1f3609120cb9671b6a3efa22d38b72e3b69ff8953a"
PAYLOAD = "b5a57a7707b6651a9a71a18f1f4f5e80a172e4e236d6d807e3c6fc432c433cc5"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/swingtrend.json").read_bytes())
    shared = horizon_spec.protocol()
    if (digest(spec) != PROTOCOL or spec["input"] != horizon_spec.PAYLOAD
            or spec["payload"] != PAYLOAD or any(spec[k] != shared[k] for k in (
                "dataset", "period", "years", "seeds", "replicates", "sessions", "block",
                "ridge", "margin", "minimum_seeds", "minimum_years", "tolerance"))):
        raise ValueError("fixed SwingTrend comparison required")
    return spec
