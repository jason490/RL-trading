"""Metered Colab evaluation of cross-sector predictors on completed observations."""

from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.sector_leads_data import folds, validate
from rl_stocks.training.supervised.sector_leads_runner import check_record
from rl_stocks.training.supervised.sector_leads_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, (x, y), (xp, yp), _ in folds(data):
        if len(x) != len(y) or len(xp) != len(yp):
            raise ValueError("complete dates required")
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record,
                         directory="sector_leads", count=12)


class SectorLeadsJob(ExpiringSupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "sector-leads"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


if __name__ == "__main__":
    launch(SectorLeadsJob, PAYLOAD)
