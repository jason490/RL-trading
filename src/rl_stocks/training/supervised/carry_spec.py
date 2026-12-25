"""Frozen executable overnight-carry comparison."""

import json
from pathlib import Path

from rl_stocks.core.contracts import digest

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = "919200e6d65dd8417e394959c59ccf9875b169c53b610a23706818d977bed112"
PAYLOAD = "49564db78fcac171a9a37b74a7e7c35f62ff930576997939db8d4062901cc7b1"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/eligible_carry.json").read_bytes())
    if digest(spec) != PROTOCOL:
        raise ValueError("fixed carry protocol required")
    return spec
