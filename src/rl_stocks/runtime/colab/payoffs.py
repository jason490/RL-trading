"""Metered, single-use payoff study with post-shutdown prediction verification."""

import argparse
import fcntl
import json
from pathlib import Path

from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.bounded_archive import extract_artifacts
from rl_stocks.runtime.colab.trpo_smoke import TrpoSmokeJob
from rl_stocks.training.supervised.forest_spec import verify_forest_environment
from rl_stocks.training.supervised.payoff_data import validate
from rl_stocks.training.supervised.payoff_runner import check_record, folds
from rl_stocks.training.supervised.payoff_spec import PAYLOAD, PROTOCOL, protocol


def verify(folder, dataset, source, source_hash):
    complete = json.loads((folder / "completion.json").read_bytes())
    if (complete["source"] != source or complete["source_hash"] != source_hash or source["dirty"]
            or complete["python"][:2] != [3, 13] or complete["execution"] != "Colab CPU"
            or complete["versions"] != verify_forest_environment()
            or complete["dataset"] != PAYLOAD or complete["protocol"] != PROTOCOL
            or complete["development_evaluated"] is not False or complete["retired_test_access"] is not False):
        raise ValueError("payoff worker identity mismatch")
    verified = {}
    for key, meta, _, (xp, _, _) in folds(dataset):
        path = folder / "payoffs" / (key + ".json")
        check_record(json.loads(path.read_bytes()), meta, xp)
        verified[path.name] = checksum(path)
    if (verified != complete["files"] or len(verified) != 9
            or {p.name for p in (folder / "payoffs").iterdir()} != set(verified)):
        raise ValueError("incomplete payoff matrix")
    return complete


class PayoffJob(TrpoSmokeJob):
    worker_script = "scripts/remote_direction.py"
    runtime_sha256 = PROTOCOL
    kind = "position-payoffs"
    validate_input = staticmethod(validate)

    def configuration(self):
        return protocol()

    def preflight(self, payload):
        verify_forest_environment()
        for _ in folds(payload):
            pass

    def admission_record(self):
        return dict(prior_units=self.ledger.value["consumed"], training_only=True,
                    provider_limits=self.ledger.provider_limits)

    def accept_artifacts(self, archive, destination, *, source, source_hash, dataset):
        if self.ledger.active["status"] != "stopped" or self.ledger.active["session"] != self.session:
            raise ValueError("verified owned shutdown required")
        folder = extract_artifacts(archive, destination, maximum_bytes=64 << 20, maximum_members=16)
        return dict(completion=verify(folder, dataset, source, source_hash),
                    archive_sha256=checksum(archive), session=self.session, cleanup_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-python", required=True)
    args = parser.parse_args()
    root = Path.cwd()
    with (root / ".runtime/allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        PayoffJob(root, args.cli_python, "CPU").run_smoke(root / "data/datasets" / PAYLOAD / "dataset.json")


if __name__ == "__main__":
    main()
