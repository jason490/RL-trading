"""Frozen hold-or-switch protocol identity."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "34f10ab0f0d2ad243b5ff809b03ec63d01a106c6e770047c7a6c2dced99b0593"
OUTPUT = ROOT / "results/hold-switch-2026-12-31"


def protocol():
    path = ROOT / "configs/experiments/hold_switch.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed hold-switch protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["features"] != ["return_1", "volatility_20", "ema_20_ratio", "ema_50_ratio",
                                    "rsi_14", "atr_14_ratio", "relative_volume_20"]
            or spec["screen_gates"]["minimum_rising_year_excess_pp"] != -2.0):
        raise ValueError("declared hold-switch contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
