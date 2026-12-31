"""Metered CPU screen on the same immutable input as short-permission."""
import json

from rl_stocks.core.contracts import digest
from rl_stocks.evaluation.leave_long_spec import PROTOCOL, ROOT, protocol
from rl_stocks.runtime.colab.short_permission import ShortPermissionJob, required_files, verify
from rl_stocks.runtime.colab.supervised import launch

RUNTIME = ROOT / "configs/experiments/leave_long_runtime.json"


def runtime():
    spec = json.loads(RUNTIME.read_bytes())
    if (spec["protocol"] != PROTOCOL or spec["dataset"] != protocol()["dataset"]
            or spec["accelerator"] != "CPU" or spec["automatic_retry"] is not False
            or spec["timeout_seconds"] != 3600 or spec["claim"] != ".runtime/leave-long-v1-claim.json"):
        raise ValueError("frozen leave-long runtime required")
    return spec


class LeaveLongJob(ShortPermissionJob):
    kind = "leave-long"
    worker_options = ("--env", "RL_OPEN_HOLD_STUDY=leave-long")
    runtime_sha256 = digest(runtime())

    def configuration(self):
        return runtime()

    def preflight(self, payload):
        required_files(self.root)
        runtime()

    @staticmethod
    def verify(folder, dataset, source, source_hash):
        complete = verify(folder, dataset, source, source_hash, study=protocol, protocol_id=PROTOCOL)
        if complete["schema"] != "leave-long-completion-v1":
            raise ValueError("wrong study completion")
        return complete


if __name__ == "__main__":
    launch(LeaveLongJob, protocol()["dataset"])
