"""Single CPU job for a lagged VIX risk comparison."""

from rl_stocks.runtime.colab.breadth import cells as tree_cells
from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.session_trees_runner import check_record
from rl_stocks.training.supervised.vix_risk_data import folds, validate
from rl_stocks.training.supervised.vix_risk_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    yield from tree_cells(data, generate=folds)


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record,
                         directory="vix_risk", count=9)


class VixRiskJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "vix-risk"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(VixRiskJob, PAYLOAD)
