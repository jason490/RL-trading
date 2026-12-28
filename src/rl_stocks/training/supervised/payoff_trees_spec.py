"""Fixed spread regression on the original separated carry folds."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import carry_spec as parent

ROOT = parent.ROOT
PAYLOAD = parent.PAYLOAD
PROTOCOL = "ecffa908e4ba3559c0702be79f2bde68f135284728008f13420adc36826a5e89"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/payoff_trees.json").read_bytes())
    if (digest(spec) != PROTOCOL or spec["parent_protocol"] != parent.PROTOCOL
            or spec["payload"] != PAYLOAD):
        raise ValueError("registered payoff tree comparison required")
    return {**parent.protocol(), **spec}
