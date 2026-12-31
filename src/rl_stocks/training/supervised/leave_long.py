"""Paired executable five-session advantages over an inherited long."""
import numpy as np

from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.runtime.colab.guard import require_colab_cpu
from rl_stocks.training.supervised.open_hold import ALPHA, FEATURES

HORIZON = 5
LAST_LABEL = "2020-12-02"
CONFIG = open_hold_config()


def advantages(window):
    """One initial share, normalized by entry open. Final close is never read."""
    if len(window) != HORIZON + 1:
        raise ValueError("six successive opens required")
    initial = window[0]["open"]
    shares = 1.
    dividends = borrowed = 0.
    for i, bar in enumerate(window):
        # Corporate actions precede orders. Entry-day entitlements are shared.
        if i:
            shares *= bar["split"]
            dividends += shares * bar["dividend"]
        if i < HORIZON:
            borrowed += shares * bar["close"] * CONFIG.borrow_rate / 252
    long = (shares * window[-1]["open"] + dividends) / initial - 1
    leg = (CONFIG.fee_bps + CONFIG.impact_bps) / 10000
    return -2 * leg - long, -4 * leg - borrowed / initial - 2 * long


def samples(episodes, before=None):
    for episode in episodes.values():
        if episode["split"] != "train":
            raise ValueError("training episodes only")
        bars = episode["bars"]
        for i in range(len(bars) - HORIZON - 1):
            end = i + HORIZON + 1
            label_date = bars[end]["session"]
            if label_date > LAST_LABEL or (before and label_date >= before):
                break
            yield episode["features"][i], advantages(bars[i + 1:end + 1]), label_date


def fit(episodes, before=None):
    require_colab_cpu()
    features, targets, dates = zip(*samples(episodes, before))
    x = np.asarray(features, dtype=float)
    if x.shape[1] != len(FEATURES) or not np.isfinite(x).all() or not np.isfinite(targets).all():
        raise ValueError("finite seven-feature training set required")
    means, scales = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    design = np.column_stack([np.ones(len(x)), (x - means) / scales])
    penalty = np.diag([0.] + [ALPHA] * len(FEATURES))
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return dict(means=means.tolist(), scales=scales.tolist(), weights=weights.tolist(),
                rows=len(x), before=before, last_label=max(dates))


def predict(model, features):
    z = (np.asarray(features) - model["means"]) / model["scales"]
    return np.r_[1., z] @ model["weights"]


def action(cash, short):
    if not np.isfinite([cash, short]).all():
        raise ValueError("finite advantage forecasts required")
    side = 1. if max(cash, short) <= 0 else (0. if cash >= short else -1.)
    return (side, 1., 1., 1.)
