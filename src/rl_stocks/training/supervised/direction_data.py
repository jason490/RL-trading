"""Purged, completed action labels on the fixed training panel only."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import Bar, digest
from rl_stocks.data.generation.datasets import Normalizer
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.features.market.zarattini_beat_the_market import NAMES, daily_inputs
from rl_stocks.features.registry.assemble import NAMES as BASE

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = "b34436384d5f417a62c62335e4702c5c014064e5402daaade1135599874485b7"


PAYLOAD = "2f16218263e764eedd4a751cf301c85728cb99d62c0c2228b8b851f59393d965"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/direction_classifiers.json").read_text())
    if digest(spec) != PROTOCOL:
        raise ValueError("fixed direction study required")
    return spec


def outcome(before, after, atr):
    if before.symbol != after.symbol or not before.session < after.session <= "2020-12-02":
        raise ValueError("ordered training pair required")
    values = [0.]
    for side in (-1, 1):
        sim = Simulator()
        sim.advance([side, 1., 1., 1.], before, after, atr)
        sim.trade(0, after.close, after.event_time, "label_liquidation")
        values.append(sim.portfolio.cash - sim.config.initial_equity)
    best = max(values)
    return (0, -1, 1)[values.index(best)] if values.count(best) == 1 else 0


def build(data, daily):
    spec = protocol()
    if digest(data) != spec["dataset"] or data["names"] != list(BASE):
        raise ValueError("fixed causal dataset required")
    rows = []
    names = set(data["manifest"]["evaluation_symbols"])
    for key, episode in sorted(data["episodes"].items()):
        if episode["split"] != "train" or episode["symbol"] not in names:
            continue
        bars = [Bar(**b) for b in episode["bars"]]
        for i, (before, after) in enumerate(zip(bars, bars[1:])):
            if before.session < spec["training_start"]:
                continue
            extra = daily_inputs(daily, before.session, before.available_time)
            rows.append([key, before.available_time, after.available_time,
                         episode["features"][i] + extra, outcome(before, after, episode["atr"][i])])
    return {"protocol": PROTOCOL, "names": list(BASE + NAMES), "rows": rows}


def split(rows, year, arm):
    if year not in (2018, 2019, 2020) or arm not in ("baseline", "zarattini"):
        raise ValueError("fixed year and input arm required")
    probe = [r for r in rows if timestamp(r[2]).year == year]
    first = min(timestamp(r[1]) for r in probe)
    fit = [r for r in rows if timestamp(r[2]) < first]
    if not fit or any(not timestamp(r[1]) < timestamp(r[2]) or r[2][:10] > "2020-12-02"
                      or r[4] not in (-1, 0, 1) or len(r[3]) != len(BASE + NAMES) for r in rows):
        raise ValueError("chronological training labels required")
    names = BASE if arm == "baseline" else BASE + NAMES
    features = [r[3][:len(names)] for r in fit]
    norm = Normalizer.fit(names, features)

    def arrays(part):
        x = [norm.transform(r[3][:len(names)], names) for r in part]
        return np.asarray(x, dtype=float), np.asarray([r[4] for r in part], dtype=int)

    return arrays(fit), arrays(probe), [r[:3] for r in probe], asdict(norm)
