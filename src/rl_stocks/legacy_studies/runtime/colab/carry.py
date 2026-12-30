"""Single-use CPU comparison of daily features and separated returns."""

from rl_stocks.runtime.colab.supervised import SupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.carry_data import folds, validate
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.carry_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (x, y), (xp, yp), _ in folds(data):
        if len(x) != len(y) or len(xp) - len(yp) != (26 if meta["year"] == 2020 else 0):
            raise ValueError("unexpected missing outcomes")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="carry", count=18)


class CarryJob(SupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "eligible-carry"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(CarryJob, PAYLOAD)
