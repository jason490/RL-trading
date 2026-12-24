"""Locked identities, also available to the pre-install Colab bootstrap."""

import json
from pathlib import Path

from rl_stocks.core.contracts import digest

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = "cd8eb27d18ca9624c05787bd261aa509cf57ea6c3abd405c432e75b55bc43b72"
PAYLOAD = "f3103eeef303e1fc29df311c5b0ae6b2b284f1185aeef18111e69b3573b2f109"
HORIZON = 5


def protocol():
    spec = json.loads((ROOT / "configs/experiments/position_payoffs.json").read_text())
    if digest(spec) != PROTOCOL or spec["sessions"] != HORIZON:
        raise ValueError("fixed payoff study required")
    return spec
