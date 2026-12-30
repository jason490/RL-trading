"""One bounded CPU comparison of Huber and paired ridge panel forecasts."""

import json

from rl_stocks.models.panel import check
from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.robust import folds, validate, verify_optimum
from rl_stocks.training.supervised.robust_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, _, (xp, _), _ in folds(data):
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    complete = verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                             protocol_id=PROTOCOL, cells=cells, check=check, directory="robust", count=18)
    for key, meta, fit, _, draws in folds(dataset):
        if meta["arm"] == "huber":
            record = json.loads((folder / "robust" / (key + ".json")).read_bytes())
            verify_optimum(record["weights"], fit, draws)
    return complete


class RobustJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "robust-panel"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(RobustJob, PAYLOAD)
