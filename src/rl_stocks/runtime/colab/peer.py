"""Verified Colab CPU comparison of peer-relative and absolute payoff regressions."""

import json

from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.supervised import SupervisedJob, launch, verify_matrix
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.peer import PAYLOAD, PROTOCOL, folds, protocol, validate


def cells(data):
    for key, meta, _, (xp, _), _ in folds(data):
        yield key, meta, xp


def verify(folder, dataset, source, source_hash):
    return verify_matrix(folder, dataset, source, source_hash, payload_id=PAYLOAD,
                         protocol_id=PROTOCOL, cells=cells, check=check_record, directory="peer", count=18)


class PeerJob(SupervisedJob):
    verify = staticmethod(verify)
    cells = staticmethod(cells)
    runtime_sha256 = PROTOCOL
    kind = "peer-payoffs"
    validate_input = staticmethod(validate)
    configuration = staticmethod(protocol)


INTERRUPTION = "22578b61ef84e9d0b3904fd2e7ac9bcb9cb615168a94d96d593ff0cea531c89e"


def reviewed_claim(root, ledger):
    evidence = root / "results/peer-payoffs-2026-12-26/interruption.json"
    if checksum(evidence) != INTERRUPTION:
        raise ValueError("original interruption receipt required")
    report = json.loads(evidence.read_bytes())
    spec = protocol()
    attempt = ledger.active
    original = json.loads((root / spec["claim"]).read_bytes())
    if (original != report["binding"] or attempt["protocol"] != original
            or attempt["session"] != report["session"] or attempt["status"] != "stopped"
            or attempt["training_verified"] or attempt["artifacts_verified"]
            or not attempt["cleanup_verified"] or attempt["charged"] < report["charged"]
            or ledger.value["consumed"] < report["project_units"] or ledger.value["budget_stopped"]):
        raise ValueError("verified stopped and accounted peer interruption required")
    return dict(spec, claim=".runtime/peer-payoffs-v1-recovery-claim.json")


class ReviewedPeerJob(PeerJob):
    def configuration(self):
        return reviewed_claim(self.root, self.ledger)

    def admission_record(self):
        return dict(super().admission_record(), interruption_sha256=INTERRUPTION)

    def setup_operation(self, script, timeout):
        if script == "check_colab_kernel.py":
            self.operation(["exec", "-s", self.session, "--timeout", str(timeout),
                            "--env", "RL_ALLOCATION_DEADLINE=" + str(self.ledger.active["deadline"]),
                            "-f", str(self.root / "scripts/check_peer_kernel.py")], timeout)
            return
        kernel = json.loads((self.output / "kernel.json").read_bytes())
        if kernel.get("expiry_armed") != self.ledger.active["deadline"]:
            raise ValueError("owned kernel expiry missing")
        super().setup_operation(script, timeout)


if __name__ == "__main__":
    launch(ReviewedPeerJob, PAYLOAD)
