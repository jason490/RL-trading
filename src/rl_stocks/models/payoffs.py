"""Portable forecasts of five-session short and long payoffs relative to cash."""

import numpy as np

from rl_stocks.inference.forest_arrays import FIELDS as TREE_FIELDS, predict_forest, validate_tree
from rl_stocks.training.supervised.payoff_data import FIELDS, SIDES
from rl_stocks.training.supervised.payoff_spec import protocol


def export(model):
    if model.n_features_in_ != len(FIELDS) or model.n_outputs_ != 2:
        raise ValueError("wrong payoff forest schema")
    return [{name: getattr(t.tree_, name).tolist() if name != "value" else t.tree_.value[:, :, 0].tolist()
             for name in TREE_FIELDS} for t in model.estimators_]


def restore(weights):
    params = protocol()["params"]
    if len(weights) != params["n_estimators"]:
        raise ValueError("wrong payoff forest size")
    return [validate_tree(tree, width=len(FIELDS), outputs=2, depth_limit=params["max_depth"])
            for tree in weights]


def predict(trees, x):
    return predict_forest(trees, x, width=len(FIELDS), outputs=2)


def directions(payoffs):
    values = np.asarray(payoffs, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("finite short and long payoffs required")
    short, long = values.T
    return np.where(short > np.maximum(0, long), -1, np.where(long > np.maximum(0, short), 1, 0))


def position_means(targets, sides):
    if set(sides) != set(SIDES):
        raise ValueError("each starting position required")
    return np.asarray([targets[sides == side].mean(axis=0) for side in SIDES])
