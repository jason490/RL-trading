"""Content identities available to the dependency-free Colab bootstrap."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import peer_spec

ROOT = peer_spec.ROOT
PROTOCOL = "84e879ea7cbde881dc1238f5191bf842f912c059acd6fcebd4967f57d160c11f"
PAYLOAD = "f3e3e385f36bb72eb851843991585a0e1b332493a283a3069abe440bc376f592"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/holding_horizon.json").read_bytes())
    shared = peer_spec.protocol()
    if digest(spec) != PROTOCOL or spec["input"] != peer_spec.PAYLOAD or any(
            spec[k] != shared[k] for k in ("dataset", "years", "seeds", "replicates", "block", "margin", "ridge")):
        raise ValueError("fixed holding horizon protocol required")
    return spec
