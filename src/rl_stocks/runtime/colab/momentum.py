"""Colab CPU job for paired daily EMA/SMI inputs."""

from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.carry_runner import check_horizons
from rl_stocks.training.supervised.momentum_data import folds, validate
from rl_stocks.training.supervised.momentum_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, _, (xp, _), _ in folds(data):
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_horizons, directory="momentum", count=18)


class MomentumJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "ema-smi"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(MomentumJob, PAYLOAD)
