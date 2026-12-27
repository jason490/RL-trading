"""Portable multi-output ridge ensemble forecasts and paired switching decisions."""

import numpy as np

from rl_stocks.training.supervised.carry_spec import protocol


def predict(weights, x):
    w = np.asarray(weights, dtype=float)
    x = np.asarray(x, dtype=float)
    if (x.ndim != 2 or x.shape[1] not in (7, 13, 19, 20)
            or w.shape != (protocol()["replicates"], 4, x.shape[1]+1)
            or not np.isfinite(w).all() or not np.isfinite(x).all()):
        raise ValueError("finite carry ensemble required")
    return x @ w[:, :, 1:].transpose(0, 2, 1) + w[:, None, :, 0]


def summarize(p):
    spec = protocol()
    if p.ndim != 3 or p.shape[0] != spec["replicates"] or p.shape[2] != 4 or not np.isfinite(p).all():
        raise ValueError("paired net and incremental forecasts required")
    return p.mean(axis=0), switch(p[:, :, :2], spec)


def switch(p, spec):
    if (p.ndim != 3 or p.shape[0] != spec["replicates"] or p.shape[2] != 2 or not np.isfinite(p).all()):
        raise ValueError("paired action forecasts required")
    values = np.stack((p[:, :, 0], np.zeros_like(p[:, :, 0]), p[:, :, 1]), axis=-1)
    # Preserve every possible previous request so fold boundaries never reset state.
    decisions = []
    for prior in range(3):
        delta = values - values[:, :, prior:prior+1]
        eligible = delta.mean(axis=0) > spec["margin"] + delta.std(axis=0)
        eligible[:, prior] = True
        decisions.append(np.where(eligible, values.mean(axis=0), -np.inf).argmax(axis=1) - 1)
    return np.stack(decisions, axis=1)
