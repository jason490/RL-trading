"""Metered Colab CPU replay of the no-fit execution-gap diagnostic."""

from pathlib import Path, PurePosixPath
import json
import tarfile

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.execution_gap import PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.bounded_archive import extract_artifacts
from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch
from rl_stocks.training.supervised.carry_spec import ROOT

RUNTIME = ROOT / "configs/experiments/execution_gap_runtime.json"
UPLOAD_TIMEOUT = 600


def runtime():
    spec = json.loads(RUNTIME.read_bytes())
    study = protocol()
    if (spec["protocol"] != PROTOCOL or spec["dataset"] != study["dataset"]
            or spec["accelerator"] != "CPU" or spec["automatic_retry"] is not False
            or spec["timeout_seconds"] != 3600
            or spec["claim"] != ".runtime/execution-gap-v1-claim.json"):
        raise ValueError("fixed execution-gap runtime required")
    return spec


def required_files(root=ROOT):
    root = Path(root)
    spec = protocol()
    folder = root / "data/datasets" / spec["dataset"]
    read_dataset(folder)
    path = folder / "dataset.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular execution-gap dataset required")
    return [path]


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
                raise ValueError("relative execution-gap asset required")
            archive.add(item, arcname=str(name), recursive=False)
    return output


def verify(folder, dataset, source, source_hash):
    complete = json.loads((folder / "completion.json").read_bytes())
    replay = json.loads((folder / "replay.json").read_bytes())
    spec = protocol()
    try:
        valid = (complete["source"] == source and complete["source_hash"] == source_hash
                 and not source["dirty"] and complete["python"][:2] == [3, 13]
                 and complete["execution"] == "Colab CPU" and complete["protocol"] == PROTOCOL
                 and complete["dataset"] == spec["dataset"]
                 and complete["training_performed"] is False
                 and complete["development_evaluated"] is True
                 and complete["retired_test_access"] is False
                 and complete["files"] == {"replay.json": checksum(folder / "replay.json")}
                 and replay["protocol"] == PROTOCOL and replay["training_performed"] is False
                 and replay["development_evaluated"] is True
                 and replay["retired_test_access"] is False
                 and replay["performance_promotion"] is False
                 and set(replay["results"]) == {"training", "development"}
                 and all(set(replay["results"][period]) == set(spec["arms"])
                         for period in replay["results"])
                 and replay["decision"]["development_used_for_decision"] is False)
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise ValueError("execution-gap worker identity mismatch")
    return complete


class ExecutionGapJob(ExpiringSupervisedJob):
    worker_script = "scripts/remote_execution_gap.py"
    kind = "execution-gap"
    training_performed = False
    download_timeout = 180
    runtime_sha256 = digest(json.loads(RUNTIME.read_bytes()))

    def configuration(self):
        return runtime()

    def validate_input(self, payload):
        spec = protocol()
        if digest(payload) != spec["dataset"]:
            raise ValueError("original immutable daily dataset required")
        return payload

    def preflight(self, payload):
        required_files(self.root)
        runtime()

    def admission_record(self):
        return dict(prior_units=self.ledger.value["consumed"], training_only=True,
                    provider_limits=self.ledger.provider_limits)

    def prepare_input(self, dataset, output, source):
        return prepare_input(self.root, dataset, output, source)

    def operation(self, args, timeout):
        if args and args[0] == "upload":
            timeout = max(timeout, UPLOAD_TIMEOUT)
        return super().operation(args, timeout)

    def accept_artifacts(self, archive, destination, *, source, source_hash, dataset):
        if self.ledger.active["status"] != "stopped" or self.ledger.active["session"] != self.session:
            raise ValueError("verified owned shutdown required")
        folder = extract_artifacts(archive, destination, maximum_bytes=32 << 20, maximum_members=16)
        return dict(completion=verify(folder, dataset, source, source_hash),
                    archive_sha256=checksum(archive), session=self.session, cleanup_verified=True)


if __name__ == "__main__":
    launch(ExecutionGapJob, protocol()["dataset"])
