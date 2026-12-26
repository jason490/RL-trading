"""Shared single-use CPU transport and verification for supervised model matrices."""

import argparse
import fcntl
import json
from pathlib import Path

from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.bounded_archive import extract_artifacts
from rl_stocks.runtime.colab.trpo_smoke import TrpoSmokeJob
from rl_stocks.training.supervised.forest_spec import verify_forest_environment


def verify_matrix(folder, dataset, source, source_hash, *, payload_id, protocol_id, cells,
                  check, directory, count):
    complete = json.loads((folder / "completion.json").read_bytes())
    if (complete["source"] != source or complete["source_hash"] != source_hash or source["dirty"]
            or complete["python"][:2] != [3, 13] or complete["execution"] != "Colab CPU"
            or complete["versions"] != verify_forest_environment()
            or complete["dataset"] != payload_id or complete["protocol"] != protocol_id
            or complete["development_evaluated"] is not False or complete["retired_test_access"] is not False):
        raise ValueError("supervised worker identity mismatch")
    verified = {}
    for key, meta, xp in cells(dataset):
        path = folder / directory / (key + ".json")
        check(json.loads(path.read_bytes()), meta, xp)
        verified[path.name] = checksum(path)
    if (verified != complete["files"] or len(verified) != count
            or {p.name for p in (folder / directory).iterdir()} != set(verified)):
        raise ValueError("incomplete supervised matrix")
    return complete


class SupervisedJob(TrpoSmokeJob):
    worker_script = "scripts/remote_direction.py"

    def preflight(self, payload):
        verify_forest_environment()
        for _ in self.cells(payload):
            pass

    def admission_record(self):
        return dict(prior_units=self.ledger.value["consumed"], training_only=True,
                    provider_limits=self.ledger.provider_limits)

    def accept_artifacts(self, archive, destination, *, source, source_hash, dataset):
        if self.ledger.active["status"] != "stopped" or self.ledger.active["session"] != self.session:
            raise ValueError("verified owned shutdown required")
        folder = extract_artifacts(archive, destination, maximum_bytes=64 << 20, maximum_members=32)
        return dict(completion=self.verify(folder, dataset, source, source_hash),
                    archive_sha256=checksum(archive), session=self.session, cleanup_verified=True)


class ExpiringSupervisedJob(SupervisedJob):
    """Arm an owned-kernel expiry before uploading data or installing dependencies."""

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


def launch(job, payload_id):
    parser = argparse.ArgumentParser(description=job.kind)
    parser.add_argument("--cli-python", required=True)
    args = parser.parse_args()
    root = Path.cwd()
    with (root / ".runtime/allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job(root, args.cli_python, "CPU").run_smoke(root / "data/datasets" / payload_id / "dataset.json")
