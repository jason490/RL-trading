"""Metered Colab CPU replay of the frozen 22-stock transfer diagnostic."""

from pathlib import Path, PurePosixPath
import json
import tarfile

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.data.validation.expanded_transfer import PROTOCOL, protocol
from rl_stocks.evaluation import carry_concentration, horizon_requests, policy_breadth
from rl_stocks.evaluation.directional_transfer import OUTPUT as DIRECTIONAL_TRANSFER
from rl_stocks.evaluation.policy_trees import RIDGE
from rl_stocks.evaluation.sector_diagnostics import OUTPUT as SECTOR_OUTPUT
from rl_stocks.evaluation.stock_transfer import STUDY as TRANSFER_STUDY
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.bounded_archive import extract_artifacts
from rl_stocks.runtime.colab.supervised import ExpiringSupervisedJob, launch
from rl_stocks.training.supervised import carry_data, horizon, policy_trees_spec as policy
from rl_stocks.training.supervised.carry_spec import ROOT

RUNTIME = ROOT / "configs/experiments/expanded_transfer_runtime.json"
UPLOAD_TIMEOUT = 600


def runtime():
    spec = json.loads(RUNTIME.read_bytes())
    study = protocol()
    if (spec["protocol"] != PROTOCOL or spec["dataset"] != study["dataset"]
            or spec["accelerator"] != "CPU" or spec["automatic_retry"] is not False
            or spec["timeout_seconds"] != 3600
            or spec["claim"] != ".runtime/expanded-transfer-v2-claim.json"):
        raise ValueError("fixed expanded-transfer runtime required")
    return spec


def _add(files, path):
    path = Path(path)
    if path.is_dir():
        for item in sorted(path.rglob("*")):
            if item.is_file() and not item.is_symlink():
                files.append(item)
        return
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular transfer input required: " + str(path))
    files.append(path)


def required_files(root=ROOT):
    """Collect every immutable input the frozen transfer audit reads."""
    root = Path(root)
    spec = protocol()
    files = []
    for identity in (spec["dataset"], carry_data.PAYLOAD, horizon.PAYLOAD, policy.PAYLOAD):
        folder = root / "data/datasets" / identity
        read_dataset(folder)
        _add(files, folder)
    receipts = (
        (policy_breadth.OUTPUT / "evaluation.json", policy_breadth.EVALUATION),
        (carry_concentration.STUDY / "evaluation.json", carry_concentration.EVALUATION),
        (horizon_requests.STUDY / "evaluation.json", horizon_requests.EVALUATION),
        (root / "results/stock-context-expansion-2026-11-08/acquisition.json", spec["receipt"]),
        (SECTOR_OUTPUT / "breadth.json", RIDGE),
        (root / "configs/universes/stock_research_132.json", spec["universe_sha256"]),
    )
    for path, expected in receipts:
        if checksum(path) != expected:
            raise ValueError("frozen transfer receipt changed: " + path.name)
        _add(files, path)
    _add(files, DIRECTIONAL_TRANSFER)
    _add(files, TRANSFER_STUDY / "transfer.json")
    acquisition = json.loads((root / "results/stock-context-expansion-2026-11-08/acquisition.json").read_bytes())
    if checksum(root / acquisition["universe"]) != spec["universe_sha256"]:
        raise ValueError("universe changed")
    _add(files, root / acquisition["universe"])
    for record in acquisition["stocks"]:
        snapshot = root / record["path"]
        if snapshot.name != record["snapshot_sha256"]:
            raise ValueError("acquisition snapshot identity changed")
        _add(files, snapshot / "snapshot.json")
    data = read_dataset(root / "data/datasets" / spec["dataset"])
    _add(files, root / "data/raw/universe-expansion" / data["manifest"]["snapshot"] / "snapshot.json")
    models = (
        (policy_breadth.source()["session"], "policy_trees", policy_breadth.source()["model_files"]),
        (json.loads((carry_concentration.STUDY / "evaluation.json").read_bytes())["session"],
         "carry", json.loads((carry_concentration.STUDY / "evaluation.json").read_bytes())["model_files"]),
        (json.loads((horizon_requests.STUDY / "evaluation.json").read_bytes())["session"],
         "horizon", json.loads((horizon_requests.STUDY / "evaluation.json").read_bytes())["model_files"]),
    )
    for session, folder, expected in models:
        directory = root / "artifacts/colab" / session / "retrieved/artifacts" / folder
        actual = {path.name: checksum(path) for path in directory.glob("*.json")}
        if actual != expected:
            raise ValueError("frozen model files changed")
        _add(files, directory)
    unique = []
    seen = set()
    for path in files:
        name = str(path.relative_to(root))
        if name in seen:
            continue
        seen.add(name)
        unique.append(path)
    return unique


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
                raise ValueError("relative transfer asset required")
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
                 and complete["development_evaluated"] is False
                 and complete["retired_test_access"] is False
                 and complete["files"] == {"replay.json": checksum(folder / "replay.json")}
                 and replay["protocol"] == PROTOCOL and replay["training_performed"] is False
                 and replay["development_evaluated"] is False
                 and replay["retired_test_access"] is False
                 and replay["performance_promotion"] is False
                 and set(replay["results"]) == {"complete", "shorter"}
                 and all(set(replay["results"][panel]) == set(spec["arms"])
                         for panel in replay["results"]))
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise ValueError("expanded transfer worker identity mismatch")
    return complete


class ExpandedTransferJob(ExpiringSupervisedJob):
    worker_script = "scripts/remote_expanded_transfer.py"
    kind = "expanded-transfer"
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
    launch(ExpandedTransferJob, protocol()["dataset"])
