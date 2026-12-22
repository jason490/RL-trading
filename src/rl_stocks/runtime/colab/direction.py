"""One explicitly reviewed CPU allocation for the direction classifiers."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.classifiers import directions, predict
from rl_stocks.runtime.colab.bounded_archive import extract_artifacts
from rl_stocks.runtime.colab.budget import BudgetStop
from rl_stocks.runtime.colab.trpo_smoke import TrpoSmokeJob
from rl_stocks.training.supervised.direction_data import PAYLOAD, PROTOCOL, protocol
from rl_stocks.training.supervised.direction_runner import folds, validate
from rl_stocks.training.supervised.forest_spec import verify_forest_environment


def verify(folder, dataset, source, source_hash):
    complete = json.loads((folder / "completion.json").read_text())
    if (complete["source"] != source or complete["source_hash"] != source_hash
            or complete["python"][:2] != [3, 13] or complete["execution"] != "Colab CPU"
            or complete["versions"] != verify_forest_environment()
            or complete["dataset"] != PAYLOAD or complete["protocol"] != PROTOCOL
            or complete["development_evaluated"] is not False or complete["retired_test_access"] is not False):
        raise ValueError("classifier runtime mismatch")
    verified = {}
    for key, arm, name, seed, (_, y), (xp, _), keys, norm in folds(validate(dataset)):
        path = folder / "classifiers" / (key + ".json")
        record = json.loads(path.read_text())
        if (record["name"], record["arm"], record["seed"], record["training_rows"],
                record["probe_rows"], record["probe_keys_sha256"]) != (
                name, arm, seed, len(y), len(xp), digest(keys)):
            raise ValueError("classifier fold or seed mismatch")
        if canonical(record["normalizer"]) != canonical(norm):
            raise ValueError("fold preprocessing changed")
        p = predict(record["weights"], name, xp)
        native = np.asarray(record["probabilities"])
        np.testing.assert_allclose(p, native, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(directions(p), directions(native))
        verified[path.name] = checksum(path)
    if verified != complete["files"] or len(verified) != 24:
        raise ValueError("incomplete classifier matrix")
    return complete


class DirectionJob(TrpoSmokeJob):
    worker_script = "scripts/remote_direction.py"
    runtime_sha256 = PROTOCOL
    kind = "direction-classifiers"
    validate_input = staticmethod(validate)

    def configuration(self):
        return protocol()

    def preflight(self, payload):
        verify_forest_environment()
        ledger = self.ledger.value
        review = ledger["resumption_reviews"][-1]
        if (ledger["budget_stopped"] or self.ledger.active["session"] != "rl-stocks-cpu-5cf97c89f1b7"
                or review["stopped_session"] != self.ledger.active["session"]
                or review["consumed_preserved"] != ledger["consumed"]
                or "direction-classifiers" not in review["authorization"]):
            raise BudgetStop("explicit classifier-only review of the exact prior stop required")

    def admission_record(self):
        return {"prior_session": self.ledger.active["session"],
                "review_sha256": digest(self.ledger.value["resumption_reviews"][-1]),
                "prior_units": self.ledger.value["consumed"], "training_only": True}

    def accept_artifacts(self, archive, destination, *, source, source_hash, dataset):
        if self.ledger.active["status"] != "stopped":
            raise ValueError("verified shutdown required")
        folder = extract_artifacts(archive, destination, maximum_bytes=128 << 20, maximum_members=40)
        return dict(completion=verify(folder, dataset, source, source_hash),
                    archive_sha256=checksum(archive), session=self.session, cleanup_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-python", required=True)
    args = parser.parse_args()
    root = Path.cwd()
    with (root / ".runtime/allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        DirectionJob(root, args.cli_python, "CPU").run_smoke(root / "data/datasets" / PAYLOAD / "dataset.json")


if __name__ == "__main__":
    main()
