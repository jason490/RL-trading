"""Align daily EMA/SMI measurements with the immutable one-session comparison."""

from collections import defaultdict

from rl_stocks.core.contracts import Bar, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.features.momentum.ema_smi import NAMES, measurements
from rl_stocks.training.supervised import horizon, momentum_spec


def align(episode, records, *, compute=measurements, ready_index=-1):
    """Return only the extra inputs, checking the original timing and feature prefix."""
    if episode["split"] != "train" or not records:
        raise ValueError("nonempty training series required")
    bars = [Bar(**b) for b in episode["bars"]]
    if bars[-1].session > "2020-12-02":
        raise ValueError("training cutoff exceeded")
    times = {b.available_time: i for i, b in enumerate(bars)}
    values = compute(bars)
    result = []
    for _, decision, execution, _, control, _ in records:
        i = times[decision]
        if (i < 200 or i+1 >= len(bars) or bars[i+1].available_time != execution
                or episode["features"][i] != control or values[i][ready_index] != 1):
            raise ValueError("incomplete or misaligned daily inputs")
        result.append(values[i])
    return result, times[records[0][1]]


def preflight(*, fields=NAMES, compute=measurements, ready_index=-1):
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
        extra, length = align(data["episodes"][key], records, compute=compute, ready_index=ready_index)
        inputs.update({(r[0], r[1]): x for r, x in zip(records, extra, strict=True)})
        warmup.append(length)
    if len(inputs) != len(rows):
        raise ValueError("duplicate indicator rows")
    combined = [[k, t, u, release, x + inputs[k, t], y] for k, t, u, release, x, y in rows]
    return dict(parent=horizon.PAYLOAD, fields=parent["fields"]+list(fields), rows=combined,
                minimum_prior_bars=min(warmup))


def validate(data):
    if digest(data) != momentum_spec.PAYLOAD or data["parent"] != horizon.PAYLOAD:
        raise ValueError("locked EMA/SMI payload required")
    return data


def folds(data):
    yield from paired_folds(validate(data), momentum_spec.protocol())


def paired_folds(data, spec):
    rows = data["rows"]
    for arm, fields in zip(spec["arms"], (horizon.NAMES, tuple(data["fields"])), strict=True):
        for key, meta, fit, probe, draws in horizon.annual_folds(rows, fields, spec):
            # Preserve the exact original control file name and metadata.
            if arm != "ridge":
                key = f"{meta['year']}-{arm}-{meta['seed']}"
                meta = dict(meta, arm=arm)
            yield key, meta, fit, probe, draws


if __name__ == "__main__":
    data = validate(preflight())
    write_once(momentum_spec.ROOT / "data/datasets" / momentum_spec.PAYLOAD / "dataset.json", canonical(data))
    print(digest(data), len(data["rows"]), data["minimum_prior_bars"])
