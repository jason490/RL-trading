"""Learned direction models with portable, non-pickle probability inference."""

import numpy as np

from rl_stocks.training.supervised.direction_data import protocol


def estimator(name, seed):
    spec = protocol()["models"][name]
    if seed not in spec["seeds"]:
        raise ValueError("undeclared classifier seed")
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression

    cls = {"logistic": LogisticRegression, "extra_trees": ExtraTreesClassifier}[name]
    return cls(random_state=seed, **spec["params"])


def export(model, name):
    if list(model.classes_) != [-1, 0, 1]:
        raise ValueError("all three action labels required")
    if name == "logistic":
        return dict(weights=model.coef_.tolist(), intercept=model.intercept_.tolist())
    return dict(trees=[dict(left=t.tree_.children_left.tolist(), right=t.tree_.children_right.tolist(),
                            feature=t.tree_.feature.tolist(), threshold=t.tree_.threshold.tolist(),
                            probabilities=t.tree_.value[:, 0, :].tolist()) for t in model.estimators_])


def checked(p, n):
    if (p.shape != (n, 3) or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-10)):
        raise ValueError("invalid three-class probabilities")
    return p


def predict(weights, name, features):
    """Class order is short, flat, long. Indicators never reach the action decoder."""
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] not in (7, 12) or not np.isfinite(x).all():
        raise ValueError("finite input matrix required")
    if name == "logistic":
        w, bias = np.array(weights["weights"]), np.array(weights["intercept"])
        if w.shape != (3, x.shape[1]) or bias.shape != (3,):
            raise ValueError("classifier width mismatch")
        z = x @ w.T + bias
        p = np.exp(z - z.max(axis=1, keepdims=True))
        return checked(p / p.sum(axis=1, keepdims=True), len(x))
    if name != "extra_trees" or len(weights["trees"]) != 64:
        raise ValueError("expected 64 extra trees")
    x = x.astype(np.float32)
    total = np.zeros((len(x), 3))
    for raw in weights["trees"]:
        left, right, col, threshold, values = (np.asarray(raw[k]) for k in
                                               ("left", "right", "feature", "threshold", "probabilities"))
        n = len(left)
        if (not 1 <= n <= 127 or any(a.shape != (n,) for a in (left, right, col, threshold))
                or any(a.dtype.kind != "i" for a in (left, right, col))
                or not np.isfinite(threshold).all()):
            raise ValueError("invalid bounded classifier tree")
        checked(values, n)
        seen, pending = set(), [(0, 0)]
        while pending:
            i, depth = pending.pop()
            if i in seen or not 0 <= i < n or depth > 6:
                raise ValueError("invalid classifier topology")
            seen.add(i)
            if left[i] == right[i] == -1:
                continue
            if not 0 <= col[i] < x.shape[1]:
                raise ValueError("invalid feature index")
            pending.extend([(left[i], depth + 1), (right[i], depth + 1)])
        if len(seen) != n:
            raise ValueError("unreachable classifier nodes")
        nodes = np.zeros(len(x), dtype=int)
        for _ in range(6):
            take = np.flatnonzero(left[nodes] != -1)
            current = nodes[take]
            branch = x[take, col[current]] <= threshold[current]
            nodes[take] = np.where(branch, left[current], right[current])
        total += values[nodes]
    return checked(total / 64, len(x))


def directions(probabilities):
    p = checked(np.asarray(probabilities), len(probabilities))
    ties = (p == p.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return np.where(ties, 0, np.argmax(p, axis=1) - 1)
