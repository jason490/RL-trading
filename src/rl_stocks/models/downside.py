"""Portable binary logistic ensembles and a fixed probability-to-position mapping."""

import numpy as np

from rl_stocks.training.supervised.downside_spec import protocol


def predict(weights, x):
    x = np.asarray(x, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (x.ndim != 2 or x.shape[1] not in (1, 7)
            or w.shape != (protocol()["replicates"], 2, x.shape[1] + 1)
            or not np.isfinite(x).all() or not np.isfinite(w).all()):
        raise ValueError("finite paired logistic ensemble required")
    logits = x @ w[:, :, 1:].transpose(0, 2, 1) + w[:, None, :, 0]
    if not np.isfinite(logits).all():
        raise ValueError("invalid risk logits")
    return np.exp(-np.logaddexp(0., -logits)).mean(axis=0)


def positions(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("paired short and long loss probabilities required")
    spec = protocol()
    return np.where(p[:, 1] < spec["threshold"], 1, np.where(p[:, 0] < spec["short_limit"], -1, 0))
