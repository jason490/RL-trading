"""Locked risk experiment identities for the default-kernel bootstrap."""

import json
from pathlib import Path

from rl_stocks.core.contracts import digest

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = "08a863575e75d55a726281e12cb692f3c94574e3fed51a05cebf06f410e01d7a"
PAYLOAD = "3bf706ad9fc94dc75db8728dd7312645a5bde7974aef68cadfbafc3888e95a83"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/downside_risk.json").read_bytes())
    if digest(spec) != PROTOCOL:
        raise ValueError("fixed downside protocol required")
    return spec
