"""Colab-only logistic training and portable probability parity for session risk."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.models.downside import logistic_probabilities
from rl_stocks.training.supervised import session_risk_spec
from rl_stocks.training.supervised.downside_runner import encode
from rl_stocks.training.supervised.logistic_worker import train
from rl_stocks.training.supervised.session_risk_data import folds


def check_record(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("changed risk fold or preprocessing")
    widths = {"volatility": (1,), "separated": (19,)}
    p = logistic_probabilities(record["weights"], xp, session_risk_spec.protocol()["replicates"],
                               widths[meta["arm"]])
    np.testing.assert_allclose(p, np.asarray(record["predictions"]), atol=1e-12, rtol=0, strict=True)
    return p


if __name__ == "__main__":
    train(Path.cwd(), study=session_risk_spec, folds=folds, directory="session_risk",
          encode=encode, check_record=check_record, classes=2)
