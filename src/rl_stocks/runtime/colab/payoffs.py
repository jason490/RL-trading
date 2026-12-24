"""Metered, single-use payoff study with post-shutdown prediction verification."""

from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.supervised import SupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.payoff_data import validate
from rl_stocks.training.supervised.payoff_runner import check_record, folds
from rl_stocks.training.supervised.payoff_spec import PAYLOAD, PROTOCOL, protocol


def cells(data):
    for key, meta, _, (xp, _, _) in folds(data):
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="payoffs", count=9)


class PayoffJob(SupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "position-payoffs"
    validate_input = staticmethod(validate)

    def configuration(self):
        spec = protocol()
        previous = self.root / spec["claim"]
        if previous.exists():
            prior = "rl-stocks-cpu-2f30acfeac75"
            summary = self.root / "artifacts/colab" / prior / "summary.json"
            if (checksum(previous) != "1bd1210ab297a55b770c469493f3d1a982986f564985744f94dd926c600f8b38"
                    or checksum(summary) != "6fb462b91db047bd7cfb62aec3e76570b51a6d5799410ec30341dcea599c05ef"
                    or self.ledger.active["session"] != prior or self.ledger.active["status"] != "stopped"
                    or self.ledger.active.get("training_verified")):
                raise ValueError("only the reviewed stopped pre-worker failure may resume")
            spec["claim"] = ".runtime/position-payoffs-setup-recovery-v1-claim.json"
        return spec


def main():
    launch(PayoffJob, PAYLOAD)


if __name__ == "__main__":
    main()
