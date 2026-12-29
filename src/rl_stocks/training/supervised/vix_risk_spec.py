"""Immutable identities for the daily tree forecast using lagged implied volatility."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import session_trees_spec as parent

ROOT = parent.ROOT
PAYLOAD = "70f1f2518f3a90aee336548dca28ecfb3a8f3c55215a1c79bfa7b449c5e79fd9"
PROTOCOL = "532077542db9e125f11c852bc7e8aa92655840738e25478e75052112882bf716"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/vix_risk.json").read_bytes())
    if (digest(spec) != PROTOCOL or spec["parent_protocol"] != parent.PROTOCOL
            or spec["risk_payload"] != parent.PAYLOAD):
        raise ValueError("registered VIX risk study required")
    return {**parent.protocol(), **spec}
