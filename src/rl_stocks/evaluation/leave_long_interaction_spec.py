"""Frozen leave-long interaction protocol and parent bindings."""

import json
from pathlib import Path

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.leave_long_spec import (
    PROTOCOL as PARENT_PROTOCOL,
    protocol as parent_protocol,
)
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "156bf1347a1abe6a5a6f6d5704b7c380dcb66b831066862016056078efd706f5"
PARENT_EVALUATION = "84ba78b05aeed16ae41ca6a44cb4491f3d4f88f6c474533c178afbfc89aadc1e"
PARENT_EVALUATION_PATH = ROOT / "results/leave-long-2026-12-31/evaluation.json"
OUTPUT = ROOT / "results/leave-long-interaction-2026-12-31"


def raw_protocol(root=ROOT):
    path = Path(root) / "configs/experiments/leave_long_interaction.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed leave-long-interaction protocol required")
    spec = json.loads(path.read_bytes())
    if (spec.get("schema") != "leave-long-interaction-v1"
            or spec.get("parent_protocol") != PARENT_PROTOCOL
            or spec.get("parent_evaluation") != PARENT_EVALUATION):
        raise ValueError("declared leave-long-interaction parent bindings required")
    if SimulationConfig().max_holding != 20:
        raise ValueError("frozen default simulator required")
    return spec


def protocol(root=ROOT):
    raw = raw_protocol(root)
    parent = parent_protocol()
    return dict(raw, dataset=parent["dataset"], parent=parent)


def parent_evaluation(root=ROOT):
    path = Path(root) / "results/leave-long-2026-12-31/evaluation.json"
    if not path.is_file() or path.is_symlink() or checksum(path) != PARENT_EVALUATION:
        raise ValueError("verified frozen parent leave-long evaluation required")
    payload = json.loads(path.read_bytes())
    if payload.get("protocol") != PARENT_PROTOCOL or payload.get("seed") != 11:
        raise ValueError("parent leave-long evaluation identity mismatch")
    return payload
