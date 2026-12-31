"""Frozen latest-year observation identity."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "f5905cf35c23f0a312b1a2fd68e315f8f0a5aeee87125738c914669ee84bc823"
OUTPUT = ROOT / "results/latest-year-observation-2026-12-31"
SNAPSHOT = "86188e0fd1a7a66576caf3a82ec0b1fe9feb0f4e17f46952329601673752773f"


def protocol():
    path = ROOT / "configs/experiments/latest_year_observation.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed latest-year observation protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["snapshot"] != SNAPSHOT
            or spec["observation"] != ["2026-01-02", "2026-12-30"]
            or spec["training_performed"] is not False
            or spec["used_for_selection"] is not False
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["arms"][-1] != "hold_switch"):
        raise ValueError("declared latest-year observation contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
