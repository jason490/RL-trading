"""Train paired binary risk models on a verified Colab CPU."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.models.downside import positions, predict
from rl_stocks.training.supervised import downside_spec
from rl_stocks.training.supervised.downside_data import folds
from rl_stocks.training.supervised.logistic_worker import train


def check_record(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("risk fold identity or preprocessing mismatch")
    p = predict(record["weights"], xp)
    native = np.asarray(record["predictions"])
    np.testing.assert_allclose(p, native, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(positions(p), positions(native))
    return p


def encode(meta, weights, native):
    return dict(metadata=meta, weights=weights[:, :, 0, :].tolist(),
                predictions=native[..., 1].mean(axis=0).tolist())


def run(root):
    train(root, study=downside_spec, folds=folds, directory="downside",
          encode=encode, check_record=check_record, classes=2)


if __name__ == "__main__":
    run(Path.cwd())
