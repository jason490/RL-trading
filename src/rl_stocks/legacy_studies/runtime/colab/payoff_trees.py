"""Single CPU job for matched long-minus-short regression."""

from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.carry_data import validate
from rl_stocks.training.supervised.payoff_trees_runner import check_record, folds
from rl_stocks.training.supervised.payoff_trees_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (x, y), (xp, yp), _ in folds(data):
        if len(x) != len(y) or len(xp) - len(yp) != (26 if meta["year"] == 2020 else 0):
            raise ValueError("unmatched payoff rows")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record,
                         directory="payoff_trees", count=9)


class PayoffTreesJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "payoff-trees"
    worker_options = ("--env", "RL_PAYOFF_TREES=" + PROTOCOL)
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(PayoffTreesJob, PAYLOAD)
