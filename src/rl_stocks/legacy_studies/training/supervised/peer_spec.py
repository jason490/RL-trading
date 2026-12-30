"""Protocol and content identities importable before Colab dependency setup."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import carry_spec

ROOT = carry_spec.ROOT
PROTOCOL = "9c80c545ec72181c493f2afc2e30f3d03cb356f52fb82f5433225fc78acc5394"
PAYLOAD = "992fe911fce30c9699f1047f815f092b8805522994424397119c366d07caf7ac"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/peer_payoffs.json").read_bytes())
    shared = carry_spec.protocol()
    if digest(spec) != PROTOCOL or spec["input"] != carry_spec.PAYLOAD or any(
            spec[k] != shared[k] for k in ("dataset", "years", "seeds", "replicates", "block", "margin", "ridge")):
        raise ValueError("fixed peer comparison required")
    return spec
