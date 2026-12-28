"""Stock breadth probability study on the original immutable session-risk data."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import session_trees_spec as parent

ROOT = parent.ROOT
PAYLOAD = parent.PAYLOAD
PROTOCOL = "b8211116d78b687280641fabc2cbb066a3505663d6f1e2e1c4a22283e35e55ef"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/breadth_risk.json").read_bytes())
    if digest(spec) != PROTOCOL or spec["parent_protocol"] != parent.PROTOCOL:
        raise ValueError("registered breadth comparison required")
    return {**parent.protocol(), **spec}
