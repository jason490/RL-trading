"""Single-use Colab CPU study of forecast downside risk."""

from rl_stocks.runtime.colab.supervised import SupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.downside_data import folds, validate
from rl_stocks.training.supervised.downside_runner import check_record
from rl_stocks.training.supervised.downside_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (_, y), (xp, _), samples in folds(data):
        counts = y[samples].sum(axis=1)
        if (counts == 0).any() or (counts == len(y)).any():
            raise ValueError("both loss classes required in every date sample")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="downside", count=18)


class DownsideJob(SupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "downside-risk"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(DownsideJob, PAYLOAD)
