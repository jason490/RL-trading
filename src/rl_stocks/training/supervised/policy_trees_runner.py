"""Train on Colab and cross-check portable policy votes against row-wise routing."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.models.policy_trees import fit_tree, predict, validate_tree
from rl_stocks.training.supervised import policy_trees_spec as study
from rl_stocks.training.supervised.carry_data import FIELDS
from rl_stocks.training.supervised.logistic_worker import train
from rl_stocks.training.supervised.policy_trees_data import folds


def check_record(record, meta, xp):
    spec = study.protocol()
    trees = record["trees"]
    if (set(record) != {"metadata", "trees", "predictions"}
            or canonical(meta) != canonical(record["metadata"])
            or canonical(meta["actions"]) != canonical(study.menu(spec))
            or len(trees) != spec["replicates"] or len(xp) != meta["probe_rows"]):
        raise ValueError("complete policy tree ensemble required")
    for tree in trees:
        validate_tree(tree, width=len(FIELDS), arms=len(meta["actions"]),
                      count=meta["training_rows"], params=spec["params"])
    scores = predict(trees, xp, len(FIELDS))
    native = np.asarray(record["predictions"])
    np.testing.assert_allclose(scores, native, rtol=0, atol=1e-12, strict=True, equal_nan=False)
    np.testing.assert_array_equal(scores.argmax(axis=1), native.argmax(axis=1))
    return scores


def route(tree, row):
    while "column" in tree:
        tree = tree["left"] if row[tree["column"]] <= tree["threshold"] else tree["right"]
    return tree["scores"]


def fit_record(meta, x, y, xp, samples, params):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    trees = [fit_tree(x, y, ids, params, panel_size=26) for ids in samples]
    native = [np.mean([route(tree, row) for tree in trees], axis=0).tolist() for row in xp]
    return dict(metadata=meta, trees=trees, predictions=native)


if __name__ == "__main__":
    train(Path.cwd(), study=study, folds=folds, directory="policy_trees",
          fit_record=fit_record, check_record=check_record)
