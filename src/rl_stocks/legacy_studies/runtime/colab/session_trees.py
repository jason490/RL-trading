"""Single CPU allocation using the existing paired risk folds."""

from rl_stocks.runtime.colab.session_risk import SessionRiskJob, cells
from rl_stocks.runtime.colab.supervised import launch, verify_matrix
from rl_stocks.training.supervised.session_trees_runner import check_record
from rl_stocks.training.supervised.session_trees_spec import PAYLOAD, PROTOCOL, protocol


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="session_trees", count=18)


class SessionTreesJob(SessionRiskJob):
    verify = staticmethod(verify)
    runtime_sha256 = PROTOCOL
    worker_options = ("--env", "RL_SESSION_TREES=" + PROTOCOL)
    kind = "session-trees"
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(SessionTreesJob, PAYLOAD)
