"""Metered CPU screen for the five-session leave-long interaction study."""

import json
from pathlib import Path, PurePosixPath
import tarfile

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.leave_long_interaction_spec import (
    PARENT_EVALUATION,
    PROTOCOL,
    ROOT,
    parent_evaluation,
    protocol,
)
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.short_permission import ShortPermissionJob, verify
from rl_stocks.runtime.colab.supervised import launch

RUNTIME = ROOT / "configs/experiments/leave_long_interaction_runtime.json"


def runtime(root=ROOT):
    spec = json.loads((Path(root) / "configs/experiments/leave_long_interaction_runtime.json").read_bytes())
    study = protocol(root)
    if (spec["protocol"] != PROTOCOL
            or spec["dataset"] != study["dataset"]
            or spec["accelerator"] != "CPU"
            or spec["automatic_retry"] is not False
            or spec["timeout_seconds"] != 3600
            or spec["claim"] != ".runtime/leave-long-interaction-v1-claim.json"):
        raise ValueError("frozen leave-long-interaction runtime required")
    return spec


def required_files(root=ROOT):
    root = Path(root)
    spec = protocol(root)
    folder = root / "data/datasets" / spec["dataset"]
    read_dataset(folder)
    dataset_path = folder / "dataset.json"
    if dataset_path.is_symlink() or not dataset_path.is_file():
        raise ValueError("regular leave-long-interaction dataset required")
    parent_evaluation(root)
    parent_path = root / "results/leave-long-2026-12-31/evaluation.json"
    if checksum(parent_path) != PARENT_EVALUATION:
        raise ValueError("verified frozen parent evaluation required")
    return [dataset_path, parent_path]


def prepare_input(root, dataset, output, source):
    root, output = Path(root), Path(output)
    captured = output.parent / "source-git.json"
    captured.write_bytes(canonical(source))
    extras = required_files(root)
    with tarfile.open(output, "w:gz", compresslevel=1) as archive:
        for name in ("src", "scripts", "configs", "pyproject.toml", "requirements.txt", "requirements.lock"):
            path = root / name
            paths = sorted(path.rglob("*")) if path.is_dir() else [path]
            for item in paths:
                if (item.is_file() and not item.is_symlink() and "__pycache__" not in item.parts
                        and item.suffix not in (".pyc", ".pyo")):
                    archive.add(item, arcname=str(item.relative_to(root)), recursive=False)
        archive.add(dataset, arcname="dataset.json")
        archive.add(captured, arcname="source-git.json")
        for item in extras:
            name = PurePosixPath(item.relative_to(root).as_posix())
            if name.is_absolute() or ".." in name.parts or any(part.startswith(".") for part in name.parts):
                raise ValueError("relative leave-long-interaction asset required")
            archive.add(item, arcname=str(name), recursive=False)
    return output


class LeaveLongInteractionJob(ShortPermissionJob):
    kind = "leave-long-interaction"
    worker_options = ("--env", "RL_OPEN_HOLD_STUDY=leave-long-interaction")
    runtime_sha256 = digest(runtime())

    def configuration(self):
        return runtime(self.root)

    def validate_input(self, payload):
        spec = protocol(self.root)
        if digest(payload) != spec["dataset"]:
            raise ValueError("original immutable daily dataset required")
        return payload

    def preflight(self, payload):
        required_files(self.root)
        runtime(self.root)

    def prepare_input(self, dataset, output, source):
        return prepare_input(self.root, dataset, output, source)

    @staticmethod
    def verify(folder, dataset, source, source_hash):
        complete = verify(folder, dataset, source, source_hash, study=protocol, protocol_id=PROTOCOL)
        if complete["schema"] != "leave-long-interaction-completion-v1":
            raise ValueError("wrong study completion")
        evaluation = json.loads((folder / "evaluation.json").read_bytes())
        if (evaluation.get("parent_evaluation") != PARENT_EVALUATION
                or evaluation.get("screen", {}).get("parent_reproduced") is not True
                or "parent_candidate" not in evaluation["results"]["training"]):
            raise ValueError("parent comparator reproduction required")
        return complete


if __name__ == "__main__":
    launch(LeaveLongInteractionJob, protocol()["dataset"])
