"""Paired five-session leave-long ridge with one standardized volatility-trend interaction."""

import numpy as np

from rl_stocks.runtime.colab.guard import require_colab_cpu
from rl_stocks.training.supervised.leave_long import (
    CONFIG,
    HORIZON,
    LAST_LABEL,
    action,
    advantages,
    samples,
)
from rl_stocks.training.supervised.open_hold import ALPHA, FEATURES

INTERACTION_PAIR = ("volatility_20", "ema_50_ratio")
VOL_INDEX = FEATURES.index(INTERACTION_PAIR[0])
TREND_INDEX = FEATURES.index(INTERACTION_PAIR[1])


def fit_from_arrays(x, targets, *, before=None, last_label=LAST_LABEL):
    """Closed-form paired ridge with fold-standardized volatility_20 * ema_50_ratio."""
    x = np.asarray(x, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if (x.ndim != 2 or x.shape[1] != len(FEATURES) or len(x) == 0
            or targets.shape != (len(x), 2)
            or not np.isfinite(x).all() or not np.isfinite(targets).all()):
        raise ValueError("finite seven-feature paired training set required")
    means = x.mean(axis=0)
    scales = np.maximum(x.std(axis=0), 1e-8)
    z = (x - means) / scales
    raw_product = z[:, VOL_INDEX] * z[:, TREND_INDEX]
    interaction_mean = float(raw_product.mean())
    interaction_scale = float(max(raw_product.std(), 1e-8))
    z_product = (raw_product - interaction_mean) / interaction_scale
    design = np.column_stack([np.ones(len(x)), z, z_product])
    penalty = np.diag([0.] + [ALPHA] * (len(FEATURES) + 1))
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return dict(
        means=means.tolist(),
        scales=scales.tolist(),
        interaction_pair=list(INTERACTION_PAIR),
        interaction_mean=interaction_mean,
        interaction_scale=interaction_scale,
        weights=weights.tolist(),
        rows=len(x),
        before=before,
        last_label=last_label,
    )


def fit(episodes, before=None):
    require_colab_cpu()
    features, targets, dates = zip(*samples(episodes, before))
    return fit_from_arrays(features, targets, before=before, last_label=max(dates))


def predict(model, features):
    z = (np.asarray(features, dtype=float) - model["means"]) / model["scales"]
    if z.shape != (len(FEATURES),):
        raise ValueError("seven causal daily features required")
    product = (z[VOL_INDEX] * z[TREND_INDEX] - model["interaction_mean"]) / model["interaction_scale"]
    return np.r_[1., z, product] @ np.asarray(model["weights"], dtype=float)


__all__ = [
    "ALPHA",
    "CONFIG",
    "FEATURES",
    "HORIZON",
    "INTERACTION_PAIR",
    "LAST_LABEL",
    "TREND_INDEX",
    "VOL_INDEX",
    "action",
    "advantages",
    "fit",
    "fit_from_arrays",
    "predict",
    "samples",
]
