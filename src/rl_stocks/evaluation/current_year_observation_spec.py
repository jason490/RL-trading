"""Frozen current-year observation identity."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "be11693bbd901cb933700ceb36fd5880d4d0bb59dd2704698a1510988e02a595"
OUTPUT = ROOT / "results/current-year-observation-2026-12-31"
SNAPSHOT = "46b59a3199e8f4f3a235b8dddb8de77c031c022cc6354c4b8d581004bd98f42f"


def protocol():
    path = ROOT / "configs/experiments/current_year_observation.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed current-year observation protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["snapshot"] != SNAPSHOT
            or spec["observation"] != ["2026-01-02", "2026-12-29"]
            or spec["training_performed"] is not False
            or spec["used_for_selection"] is not False
            or spec["simulation"]["schema"] != "open-hold-v1"):
        raise ValueError("declared current-year observation contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
