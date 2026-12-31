"""Frozen drawdown-exposure protocol identity."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "bf13cf6f8755748a77eeb35da75d109e41bbf974a072600f3ba716be6c449d82"
OUTPUT = ROOT / "results/drawdown-exposure-2026-12-31"


def protocol():
    path = ROOT / "configs/experiments/drawdown_exposure.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed drawdown-exposure protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["risk_features"] != ["volatility_20", "atr_14_ratio", "price_drawdown_252"]):
        raise ValueError("declared drawdown-exposure contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
