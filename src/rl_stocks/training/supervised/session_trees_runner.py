"""Colab-only bagged downside trees with portable class probabilities."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.inference.forest_arrays import FIELDS, predict_forest, validate_tree
from rl_stocks.training.supervised import session_trees_spec as study
from rl_stocks.training.supervised.logistic_worker import train
from rl_stocks.training.supervised.session_risk_data import folds


def check_record(record, meta, xp):
    spec = study.protocol()
    if canonical(meta) != canonical(record["metadata"]):
        raise ValueError("risk fold changed")
    width = {"volatility": 1, "separated": 19, "breadth": 5, "vix": 3}[meta["arm"]]
    trees = record["trees"]
    if len(trees) != 2 or any(len(side) != spec["replicates"] for side in trees):
        raise ValueError("two complete sets of trees required")
    probabilities = []
    for side in trees:
        forest = [validate_tree(t, width=width, depth_limit=spec["params"]["max_depth"]) for t in side]
        if any(np.any((t["value"] < 0) | (t["value"] > 1)) for t in forest):
            raise ValueError("invalid node probability")
        probabilities.append(predict_forest(forest, xp, width=width))
    p = np.column_stack(probabilities)
    np.testing.assert_allclose(p, np.asarray(record["predictions"]), atol=1e-12, rtol=0, strict=True)
    return p


def fit_trees(meta, x, y, xp, samples, params):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.tree import DecisionTreeClassifier

    trees = [[], []]
    native = np.zeros((len(xp), 2))
    for i, sample in enumerate(samples):
        for side in range(2):
            model = DecisionTreeClassifier(**params, random_state=meta["seed"]+i)
            model.fit(x[sample], y[sample, side])
            if list(model.classes_) != [0, 1]:
                raise ValueError("both loss classes required")
            nodes = model.tree_
            tree = {k: getattr(nodes, k).tolist() for k in FIELDS if k != "value"}
            values = nodes.value[:, 0, :]
            tree["value"] = (values[:, 1] / values.sum(axis=1)).tolist()
            trees[side].append(tree)
            native[:, side] += model.predict_proba(xp)[:, 1]
    return dict(metadata=meta, trees=trees, predictions=(native/len(samples)).tolist())


if __name__ == "__main__":
    train(Path.cwd(), study=study, folds=folds, directory="session_trees",
          fit_record=fit_trees, check_record=check_record)
