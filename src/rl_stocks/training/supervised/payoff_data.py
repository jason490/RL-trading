"""Counterfactual inventory paths using only the original pre-2021 panel."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np

from rl_stocks.core.contracts import Bar, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.features.registry.assemble import NAMES

from rl_stocks.training.supervised.payoff_spec import HORIZON, PAYLOAD, PROTOCOL, ROOT, protocol

FIELDS = NAMES + ("held_side", "exposure", "age", "stop_ratio", "near_ratio", "far_ratio", "near_done")
SIDES = (-1, 0, 1)


def features(sim, price, daily):
    p = sim.portfolio
    equity = p.equity(price)
    if equity <= 0 or len(daily) != len(NAMES) or bool(p.quantity) != bool(sim.protection):
        raise ValueError("invalid account or feature schema")
    distances = [v / price - 1 for v in sim.protection] if sim.protection else [0.] * 3
    return [*daily, int(np.sign(p.quantity)), p.quantity * price / equity, p.age,
            *distances, int(sim.near_done)]


def advance(sim, bars, atr, start, side, length=HORIZON):
    if side not in SIDES or start < 0 or length <= 0 or start + length >= len(bars):
        raise ValueError("complete simulation block required")
    rows = []
    for i in range(start, start + length):
        before, after = bars[i:i + 2]
        if before.symbol != after.symbol or not before.session < after.session <= "2020-12-02":
            raise ValueError("training-only chronological bars required")
        row = sim.advance([side, 1., 1., 1.], before, after, atr[i])
        if row["equity"] <= 0:
            raise ValueError("bankruptcy ends the study")
        row["session"] = after.session
        rows.append(row)
    return rows


def targets(sim, bars, atr, start):
    initial = sim.portfolio.equity(bars[start].close)
    ends = [advance(deepcopy(sim), bars, atr, start, side)[-1]["equity"] for side in SIDES]
    return [(ends[j] - ends[1]) / initial for j in (0, 2)]


def build(data):
    spec = protocol()
    if digest(data) != spec["dataset"] or data["names"] != list(NAMES):
        raise ValueError("original daily panel required")
    rows = []
    for key, ep in sorted(data["episodes"].items()):
        if ep["split"] != "train" or ep["symbol"] not in data["manifest"]["evaluation_symbols"]:
            continue
        bars = [Bar(**b) for b in ep["bars"]]
        atr = ep["atr"]
        anchor = next(i for i, b in enumerate(bars) if b.session == spec["anchor"])
        for i in range(anchor % HORIZON, len(bars) - HORIZON, HORIZON):
            if i < HORIZON or bars[i].session < spec["fit_start"]:
                continue
            for history in SIDES:
                sim = Simulator()
                advance(sim, bars, atr, i - HORIZON, history)
                x = features(sim, bars[i].close, ep["features"][i])
                rows.append([key, bars[i].available_time, bars[i + 1].session,
                             bars[i + HORIZON].available_time, history, x, targets(sim, bars, atr, i)])
    return dict(protocol=PROTOCOL, fields=list(FIELDS), rows=rows)


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL or data["fields"] != list(FIELDS):
        raise ValueError("approved payoff payload required")
    return data


def split(rows, year):
    if year not in protocol()["years"]:
        raise ValueError("undeclared payoff year")
    if any(not r[1][:10] < r[2] <= r[3][:10] <= "2020-12-02" or timestamp(r[1]) >= timestamp(r[3])
           or r[4] not in SIDES or r[5][len(NAMES)] not in SIDES for r in rows):
        raise ValueError("ordered training-only payoff labels required")
    probe = [r for r in rows if int(r[2][:4]) == year]
    first = min(timestamp(r[1]) for r in probe)
    fit = [r for r in rows if timestamp(r[3]) < first]
    norm = Normalizer.fit(FIELDS, [r[5] for r in fit])

    def arrays(part):
        x = np.asarray([norm.transform(r[5], FIELDS) for r in part])
        y = np.asarray([r[6] for r in part], dtype=float)
        if y.shape != (len(part), 2) or not np.isfinite(y).all():
            raise ValueError("two finite relative payoff targets required")
        return x, y, np.asarray([r[5][len(NAMES)] for r in part], dtype=int)

    return arrays(fit), arrays(probe), [r[:5] for r in probe], asdict(norm)


def main():
    root = ROOT / "data/datasets"
    data = validate(build(read_dataset(root / protocol()["dataset"])))
    write_once(root / PAYLOAD / "dataset.json", canonical(data))
    print(PAYLOAD, len(data["rows"]))


if __name__ == "__main__":
    main()
