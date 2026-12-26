"""Restore daily panel regressions independently of scikit-learn."""

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.inference.forest_arrays import FIELDS, predict_forest, validate_tree
from rl_stocks.models.carry import switch
from rl_stocks.training.supervised.panel_spec import protocol


def export(model):
    if model.n_features_in_ != 7 or model.n_outputs_ != 2:
        raise ValueError("two target panel forest required")
    return [{k: getattr(t.tree_, k).tolist() if k != "value" else t.tree_.value[:, :, 0].tolist()
             for k in FIELDS} for t in model.estimators_]


def predict(weights, arm, xp):
    spec = protocol()
    if (arm not in (*spec["arms"], "huber") or len(weights) != spec["replicates"] or xp.ndim != 2
            or xp.shape[1] != 7 or not np.isfinite(xp).all()):
        raise ValueError("fixed seven-input panel forecast required")
    if arm in ("ridge", "huber"):
        w = np.array(weights, dtype=float)
        if w.shape != (spec["replicates"], 2, 8) or not np.isfinite(w).all():
            raise ValueError("finite paired linear weights required")
        return xp @ w[:, :, 1:].transpose(0, 2, 1) + w[:, None, :, 0]
    trees = spec["trees"]
    result = []
    for forest in weights:
        if len(forest) != trees["n_estimators"]:
            raise ValueError("incomplete panel forest")
        arrays = [validate_tree(t, width=7, outputs=2, depth_limit=trees["max_depth"]) for t in forest]
        result.append(predict_forest(arrays, xp, width=7, outputs=2))
    return np.array(result)


def decisions(values):
    if values.ndim != 3 or values.shape[2] != 2:
        raise ValueError("paired forecasts required")
    return values.mean(axis=0), switch(values, protocol())


def check(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("panel fold or transform changed")
    forecasts, actions = decisions(predict(record["weights"], meta["arm"], xp))
    np.testing.assert_allclose(forecasts, np.asarray(record["forecast"]), rtol=0, atol=1e-12, strict=True)
    np.testing.assert_array_equal(actions, np.asarray(record["decisions"]), strict=True)
    return forecasts, actions
