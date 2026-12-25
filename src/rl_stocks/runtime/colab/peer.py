"""Verified Colab CPU comparison of peer-relative and absolute payoff regressions."""

from rl_stocks.runtime.colab.supervised import SupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.peer import PAYLOAD, PROTOCOL, folds, protocol, validate


def cells(data):
    for key, meta, _, (xp, _), _ in folds(data):
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="peer", count=18)


class PeerJob(SupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "peer-payoffs"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(PeerJob, PAYLOAD)
