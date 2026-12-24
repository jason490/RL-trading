"""Portable multinomial ensembles with uncertainty-aware expected payoffs."""

import numpy as np

from rl_stocks.training.supervised.distribution_spec import protocol


def predict(weights, x):
    w = np.asarray(weights, dtype=float)
    x = np.asarray(x, dtype=float)
    if (x.ndim != 2 or x.shape[1] not in (1, 7)
            or w.shape != (protocol()["replicates"], 2, 3, x.shape[1] + 1)
            or not np.isfinite(w).all() or not np.isfinite(x).all()):
        raise ValueError("finite paired three-class models required")
    logits = np.einsum("nf,rscf->rnsc", x, w[..., 1:]) + w[:, None, :, :, 0]
    if not np.isfinite(logits).all():
        raise ValueError("invalid distribution logits")
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def summarize(probabilities, values):
    p, v = np.asarray(probabilities), np.asarray(values)
    if (p.ndim != 4 or p.shape[0] != protocol()["replicates"] or p.shape[2:] != (2, 3)
            or v.shape != (2, 3) or not np.isfinite(v).all() or not np.all(np.diff(v) > 0)
            or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=-1), 1, atol=1e-12, rtol=0)):
        raise ValueError("normalized probabilities and ordered class values required")
    estimates = (p * v).sum(axis=-1)
    return dict(probabilities=p.mean(axis=0), expected=estimates.mean(axis=0), sd=estimates.std(axis=0))


def positions(summary):
    mu, sd = summary["expected"], summary["sd"]
    exclude_long = mu[:, 1] + sd[:, 1] < 0
    allow_short = mu[:, 0] - sd[:, 0] > 0
    return np.where(exclude_long, np.where(allow_short, -1, 0), 1)
