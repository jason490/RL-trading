"""Single-use Colab CPU study for multinomial payoff forecasts."""

import numpy as np

from rl_stocks.runtime.colab.supervised import SupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.distribution_data import folds, validate
from rl_stocks.training.supervised.distribution_runner import check_record
from rl_stocks.training.supervised.distribution_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (_, y), (xp, _), samples in folds(data):
        if any(not np.all((y[samples] == c).any(axis=1)) for c in range(3)):
            raise ValueError("every date sample must contain both tails and middle per side")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="distribution", count=18)


class DistributionJob(SupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "payoff-distribution"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(DistributionJob, PAYLOAD)
