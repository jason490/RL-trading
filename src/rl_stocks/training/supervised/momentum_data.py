"""Align daily EMA/SMI measurements with the immutable one-session comparison."""

from collections import defaultdict

from rl_stocks.core.contracts import Bar, digest
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.features.momentum.ema_smi import NAMES, measurements
from rl_stocks.training.supervised import horizon


def align(episode, records):
    """Return only the extra inputs, checking the original timing and feature prefix."""
    if episode["split"] != "train" or not records:
        raise ValueError("nonempty training series required")
    bars = [Bar(**b) for b in episode["bars"]]
    if bars[-1].session > "2020-12-02":
        raise ValueError("training cutoff exceeded")
    times = {b.available_time: i for i, b in enumerate(bars)}
    values = measurements(bars)
    result = []
    for _, decision, execution, _, control, _ in records:
        i = times[decision]
        if (i < 200 or i+1 >= len(bars) or bars[i+1].available_time != execution
                or episode["features"][i] != control or values[i][-1] != 1):
            raise ValueError("incomplete or misaligned daily inputs")
        result.append(values[i])
    return result, times[records[0][1]]


def preflight():
    root = horizon.ROOT / "data/datasets"
    data = read_dataset(root / horizon.protocol()["dataset"])
    parent = horizon.validate(read_dataset(root / horizon.PAYLOAD))
    rows = parent["rows"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(row)
    expected = {s + "-train-0" for s in data["manifest"]["evaluation_symbols"]}
    if set(grouped) != expected or len(expected) != 26:
        raise ValueError("original accounts required")
    inputs, warmup = {}, []
    for key, records in grouped.items():
        extra, length = align(data["episodes"][key], records)
        inputs.update({(r[0], r[1]): x for r, x in zip(records, extra, strict=True)})
        warmup.append(length)
    if len(inputs) != len(rows):
        raise ValueError("duplicate momentum rows")
    combined = [[k, t, u, release, x + inputs[k, t], y] for k, t, u, release, x, y in rows]
    return dict(parent=horizon.PAYLOAD, fields=parent["fields"]+list(NAMES), rows=combined,
                minimum_prior_bars=min(warmup))


if __name__ == "__main__":
    data = preflight()
    print(digest(data), len(data["rows"]), data["minimum_prior_bars"])
