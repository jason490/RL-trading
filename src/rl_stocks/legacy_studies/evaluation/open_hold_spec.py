"""Frozen open-hold comparison protocol identity."""

import json

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_spec import ROOT

PROTOCOL = "35e9c6c61f69460fdf8e66e06310496296ba41b8cfd74f91a865dd2259e543dc"
CHECKPOINTS = (16384, 32768, 49152)
OUTPUT = ROOT / "results/open-hold-compare-2026-12-30"


def protocol():
    path = ROOT / "configs/experiments/open_hold_compare.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed open-hold comparison protocol required")
    spec = json.loads(path.read_bytes())
    if (spec["dataset"] != "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
            or spec["simulation"]["schema"] != "open-hold-v1"
            or spec["rl"]["steps"] != 49152 or spec["rl"]["seed_screen"] != 11):
        raise ValueError("declared open-hold comparison contract required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec
