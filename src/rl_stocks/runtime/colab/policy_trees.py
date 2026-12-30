"""Single-use Colab CPU job for full holding-cycle policy decisions."""

from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.policy_trees_data import folds, validate
from rl_stocks.training.supervised.policy_trees_runner import check_record
from rl_stocks.training.supervised.policy_trees_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (x, y), (xp, yp), _ in folds(data):
        if len(x) != len(y) or len(xp)-len(yp) != (26 if meta["year"] == 2020 else 0):
            raise ValueError("unmatched action-payoff rows")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record,
                         directory="policy_trees", count=9)


class PolicyTreesJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "policy-trees"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(PolicyTreesJob, PAYLOAD)
