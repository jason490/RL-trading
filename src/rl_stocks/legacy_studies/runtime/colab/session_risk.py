"""Colab CPU study of one-session loss probabilities."""

from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.session_risk_data import folds, validate
from rl_stocks.training.supervised.session_risk_runner import check_record
from rl_stocks.training.supervised.session_risk_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (_, y), (xp, _), samples in folds(data):
        counts = y[samples].sum(axis=1)
        if (counts == 0).any() or (counts == len(y)).any():
            raise ValueError("both loss classes required in every date sample")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="session_risk", count=18)


class SessionRiskJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "session-risk"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(SessionRiskJob, PAYLOAD)
