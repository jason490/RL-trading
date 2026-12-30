"""Train paired multinomial forecasts and verify portable numeric exports."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.models.payoff_distribution import positions, predict, summarize
from rl_stocks.training.supervised import distribution_spec
from rl_stocks.training.supervised.distribution_data import folds
from rl_stocks.training.supervised.logistic_worker import train


def encode(meta, weights, native):
    summary = summarize(native, meta["values"])
    return dict(metadata=meta, weights=weights.tolist(),
                predictions={key: value.tolist() for key, value in summary.items()})


def check_record(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("distribution fold identity or preprocessing mismatch")
    restored = summarize(predict(record["weights"], xp), meta["values"])
    native = {key: np.asarray(value) for key, value in record["predictions"].items()}
    if native.keys() != restored.keys():
        raise ValueError("incomplete forecast export")
    for key, value in restored.items():
        np.testing.assert_allclose(value, native[key], rtol=0, atol=1e-12, strict=True)
    np.testing.assert_array_equal(positions(restored), positions(native))
    return restored


def run(root):
    train(root, study=distribution_spec, folds=folds, directory="distribution",
          encode=encode, check_record=check_record, classes=3)


if __name__ == "__main__":
    run(Path.cwd())
