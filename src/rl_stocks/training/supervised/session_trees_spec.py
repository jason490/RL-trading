"""Single bounded model substitution on the existing risk dataset."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import session_risk_spec as parent

ROOT = parent.ROOT
PAYLOAD = parent.PAYLOAD
PROTOCOL = "5eaed863da2dd198126bc5f1289f3424de70ecfc83b1bb1319679dd2dd3b2af2"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/session_trees.json").read_bytes())
    if digest(spec) != PROTOCOL or spec["parent_protocol"] != parent.PROTOCOL:
        raise ValueError("registered session tree study required")
    return {**parent.protocol(), **spec}
