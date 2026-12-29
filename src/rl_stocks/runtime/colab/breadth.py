"""Single bounded CPU job for synchronized breadth features."""

from rl_stocks.runtime.colab.session_risk import SessionRiskJob
from rl_stocks.runtime.colab.supervised import launch, verify_matrix
from rl_stocks.training.supervised.breadth_data import folds
from rl_stocks.training.supervised.breadth_spec import PAYLOAD, PROTOCOL, protocol
from rl_stocks.training.supervised.session_trees_runner import check_record


def cells(data, generate=folds):
    for key, meta, (_, y), (xp, _), samples in generate(data):
        counts = y[samples].sum(axis=1)
        if (counts == 0).any() or (counts == len(y)).any():
            raise ValueError("both classes required in every sample")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="breadth", count=9)


class BreadthJob(SessionRiskJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    worker_options = ("--env", "RL_BREADTH_RISK=" + PROTOCOL)
    kind = "breadth-risk"
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(BreadthJob, PAYLOAD)
