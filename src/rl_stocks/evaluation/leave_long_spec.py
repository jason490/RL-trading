"""Frozen leave-long protocol identity."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "4aa1c41dbb1aea727b46b0bad5d7683bd0b5498034c3dd73e307bab261183f9f"
OUTPUT = ROOT / "results/leave-long-2026-12-31"


def protocol():
    path = ROOT / "configs/experiments/leave_long.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed leave-long protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["features"] != ["return_1", "volatility_20", "ema_20_ratio", "ema_50_ratio",
                                    "rsi_14", "atr_14_ratio", "relative_volume_20"]
            or spec["candidate"]["horizon"] != 5
            or spec["screen_gates"]["minimum_rising_year_excess_pp"] != -2.0):
        raise ValueError("declared leave-long contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
