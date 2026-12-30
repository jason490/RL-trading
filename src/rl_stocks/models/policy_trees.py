"""Portable welfare-maximizing trees over simulated net returns."""

import math

import numpy as np


def fit_tree(x, y, sample, params, panel_size):
    """Greedy empirical policy learning. Only the owned Colab worker can fit."""
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    minimum = math.ceil(params["min_fraction"] * len(sample))

    def grow(ids, depth):
        values = y[ids]
        node = dict(count=len(ids), scores=values.mean(axis=0).tolist())
        if depth == params["max_depth"] or len(ids) < 2*minimum:
            return node
        total = values.sum(axis=0)
        best = total.max() + 1e-12
        candidate = None
        features = x[ids]
        cuts = np.quantile(features, params["quantiles"], axis=0)
        for column, thresholds in enumerate(cuts.T):
            for threshold in thresholds:
                left = features[:, column] <= threshold
                if min(left.sum(), (~left).sum()) < minimum:
                    continue
                subtotal = values[left].sum(axis=0)
                score = subtotal.max() + (total-subtotal).max()
                if score <= best:
                    continue
                parts = ids[left], ids[~left]
                if any(len(np.unique(p // panel_size)) < params["min_dates"] for p in parts):
                    continue
                best = score
                candidate = column, float(threshold), parts
        if candidate is not None:
            column, threshold, (left, right) = candidate
            node.update(column=column, threshold=threshold, left=grow(left, depth+1),
                        right=grow(right, depth+1))
        return node

    return grow(sample, 0)


def validate_tree(tree, *, width, arms, count, params):
    """Reject malformed scores, stale structure and unsupported decision paths."""
    minimum = math.ceil(params["min_fraction"] * count)

    def visit(node, depth):
        if not isinstance(node, dict) or set(node) not in (
                {"count", "scores"}, {"count", "scores", "column", "threshold", "left", "right"}):
            raise ValueError("invalid policy node")
        n = node["count"]
        values = np.asarray(node["scores"])
        if (type(n) is not int or n < minimum or depth > params["max_depth"]
                or values.shape != (arms,) or values.dtype.kind != "f"
                or not np.isfinite(values).all() or values[0] != 0):
            raise ValueError("invalid policy scores or support")
        if "column" in node:
            if (type(node["column"]) is not int or not 0 <= node["column"] < width
                    or type(node["threshold"]) is not float or not math.isfinite(node["threshold"])):
                raise ValueError("invalid split")
            left, right = (visit(node[k], depth+1) for k in ("left", "right"))
            if (left[0]+right[0] != n or not np.allclose(
                    left[1]+right[1], n*values, rtol=1e-10, atol=1e-10)
                    or left[1].max()+right[1].max() <= n*values.max()):
                raise ValueError("inconsistent split utility")
        return n, n*values

    if visit(tree, 0)[0] != count:
        raise ValueError("unexpected bootstrap size")


def predict(trees, x, width, *, roots=False):
    """Compute average leaf utilities, or unsplit utilities with the same samples."""
    x = np.asarray(x)
    if not trees or x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError("complete finite prediction matrix required")
    output = np.zeros((len(x), len(trees[0]["scores"])))

    def add(node, ids):
        if roots or "column" not in node:
            output[ids] += node["scores"]
        else:
            left = x[ids, node["column"]] <= node["threshold"]
            add(node["left"], ids[left])
            add(node["right"], ids[~left])

    for tree in trees:
        add(tree, np.arange(len(x)))
    output /= len(trees)
    if not np.isfinite(output).all():
        raise ValueError("nonfinite policy score")
    return output
