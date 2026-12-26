"""Fixed annual panel folds and independently verifiable penalized Huber regressions."""

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.training.supervised import panel, robust_spec


def validate(data):
    if digest(data) != robust_spec.PAYLOAD:
        raise ValueError("locked robust payload required")
    return data


def folds(data):
    yield from panel.annual_folds(validate(data)["rows"], robust_spec.protocol())


def scale(y, spec):
    delta = spec["delta_multiplier"] * spec["mad_scale"] * np.median(np.abs(y - np.median(y)))
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("positive training MAD required")
    return delta


def gradient(design, y, beta, delta, penalty):
    residual = design @ beta - y
    return design.T @ np.clip(residual, -delta, delta) / len(y) + penalty * beta


def penalty_vector(width, spec):
    return np.r_[0., np.full(width - 1, spec["ridge"])]


def fit_huber(x, y, ridge, spec):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    design = np.column_stack((np.ones(len(x)), x))
    penalty = penalty_vector(design.shape[1], spec)
    result = ridge.copy()
    for target, beta in zip(y.T, result, strict=True):
        delta = scale(target, spec)
        for _ in range(spec["max_iterations"]):
            residual = np.abs(design @ beta - target)
            weights = delta / np.maximum(residual, delta)
            lhs = design.T * weights / len(target)
            beta[:] = np.linalg.solve(lhs @ design + np.diag(penalty), lhs @ target)
            if np.max(np.abs(gradient(design, target, beta, delta, penalty))) <= spec["gradient_tolerance"]:
                break
        else:
            raise ValueError("Huber gradient failed to converge")
    return result


def verify_optimum(weights, fit, draws):
    """Recompute each independent training gradient after retrieval, without fitting."""
    spec = robust_spec.protocol()
    x, y = fit
    design = np.column_stack((np.ones(len(x)), x))
    penalty = penalty_vector(design.shape[1], spec)
    maximum = 0.
    for sample, pair in zip(draws, np.asarray(weights), strict=True):
        for target, beta in zip(y[sample].T, pair, strict=True):
            g = gradient(design[sample], target, beta, scale(target, spec), penalty)
            if not np.isfinite(g).all() or np.max(np.abs(g)) > spec["gradient_tolerance"]:
                raise ValueError("retrieved Huber gradient failed")
            maximum = max(maximum, float(np.max(np.abs(g))))
    return maximum


if __name__ == "__main__":
    payload = robust_spec.preflight()
    write_once(robust_spec.ROOT / "data/datasets" / robust_spec.PAYLOAD / "dataset.json", canonical(payload))
    print(robust_spec.PAYLOAD, len(payload["rows"]))
