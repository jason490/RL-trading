"""Frozen SPY-context protocol identity."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "30b4732dd7da7e6aad2d9f45112856fa0c893398bec2b61c2cd18f7aeb04c231"
OUTPUT = ROOT / "results/spy-context-2026-12-31"


def protocol():
    path = ROOT / "configs/experiments/spy_context.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed SPY-context protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["context_features"] != ["market_return_20", "market_volatility_20",
                                            "relative_market_return_20"]):
        raise ValueError("declared SPY-context contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
