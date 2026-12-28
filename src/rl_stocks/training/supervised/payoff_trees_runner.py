"""Colab fitting and portable validation of long-minus-short payoff regressors."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.inference.forest_arrays import FIELDS, predict_forest, validate_tree
from rl_stocks.training.supervised import carry_data as carry
from rl_stocks.training.supervised import payoff_trees_spec as study
from rl_stocks.training.supervised.logistic_worker import train


def folds(data):
    for name, meta, fit, probe, samples in carry.folds(data):
        if meta["arm"] == "separated":
            yield name, meta, fit, probe, samples


def spread(y):
    return y[:, 1] - y[:, 0]


def check_record(record, meta, xp):
    spec = study.protocol()
    width = len(carry.FIELDS)
    if (canonical(meta) != canonical(record["metadata"])
            or meta["arm"] != "separated" or len(record["trees"]) != spec["replicates"]):
        raise ValueError("complete separated payoff ensemble required")
    trees = [validate_tree(t, width=width, depth_limit=spec["params"]["max_depth"])
             for t in record["trees"]]
    prediction = predict_forest(trees, xp, width=width)
    np.testing.assert_allclose(prediction, np.asarray(record["predictions"]), atol=1e-12,
                               rtol=0, strict=True, equal_nan=False)
    return prediction


def fit_record(meta, x, y, xp, samples, params):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.tree import DecisionTreeRegressor

    target = spread(y)
    trees = []
    native = np.zeros(len(xp))
    for i, sample in enumerate(samples):
        model = DecisionTreeRegressor(**params, random_state=meta["seed"]+i)
        model.fit(x[sample], target[sample])
        native += model.predict(xp)
        trees.append({k: getattr(model.tree_, k).reshape(-1).tolist() for k in FIELDS})
    return dict(metadata=meta, trees=trees, predictions=(native / len(trees)).tolist())


if __name__ == "__main__":
    train(Path.cwd(), study=study, folds=folds, directory="payoff_trees",
          fit_record=fit_record, check_record=check_record)
