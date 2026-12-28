"""Single-claim CPU engineering run with original ledger and mandatory cleanup."""

import argparse
import fcntl
import json
from pathlib import Path, PurePosixPath
import signal
import tarfile
import time

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.provenance import repository_state, source_identity
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.budget import BudgetStop, execution_window
from rl_stocks.runtime.colab.runner import ColabJob
from rl_stocks.runtime.colab.transport import TransportLost, export_ready
from rl_stocks.runtime.colab.trpo_smoke_artifacts import accept
from rl_stocks.training.trpo_smoke import PROTOCOL_SHA256, validate_dataset

RUNTIME_SHA256 = "f798e3cdc0e37ac0e923519312ff2257bbb1d0394bf4909fdea565d0bb43f372"


def runtime_spec(root):
    spec = json.loads((Path(root) / "configs/experiments/trpo_smoke_runtime.json").read_text())
    if digest(spec) != RUNTIME_SHA256 or spec["smoke_protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("fixed engineering allocation contract required")
    receipt = Path(root) / "results/trpo-feasibility-2026-11-04/cross-machine-acceptance.json"
    if checksum(receipt) != spec["reference_acceptance_sha256"]:
        raise ValueError("prior exact Colab reference acceptance required")
    return spec


def prepare_upload(root, dataset, output, source, *, extra_files=()):
    """Allowlist research files; never include secrets, artifacts or Python caches."""
    root, output = Path(root), Path(output)
    extras = []
    seen = set()
    for file, name in extra_files:
        file, name = Path(file), PurePosixPath(name)
        if (name.is_absolute() or not name.parts or ".." in name.parts
                or any(part.startswith(".") for part in name.parts)
                or str(name) in seen or name.parts[0] not in ("tanh-bundles", "results", "compute-sources.json")
                or file.is_symlink() or not file.is_file() or file.name.startswith(".")
                or file.stat().st_size > 16 * 1024 * 1024):
            raise ValueError("explicit bounded regular inference assets required")
        seen.add(str(name))
        extras.append((file, str(name)))
    captured = output.parent / "source-git.json"
    captured.write_bytes(canonical(source))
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
        for file, name in extras:
            archive.add(file, arcname=name, recursive=False)
    return output


class TrpoSmokeJob(ColabJob):
    download_timeout = 120
    worker_script = "scripts/remote_trpo_smoke.py"
    runtime_sha256 = RUNTIME_SHA256
    kind = "trpo-native-engineering-smoke"
    training_performed = True
    worker_options = ()

    def configuration(self):
        return runtime_spec(self.root)

    def admission_record(self):
        return None

    def validate_input(self, payload):
        return validate_dataset(payload)

    def preflight(self, payload):
        """Specialized inference jobs may require additional completed evidence."""

    def prepare_input(self, dataset, output, source):
        return prepare_upload(self.root, dataset, output, source)

    def accept_artifacts(self, archive, destination, *, source, source_hash, dataset):
        return accept(archive, destination, source=source, source_hash=source_hash, dataset=dataset)

    def guard_allowance(self, seconds):
        active = self.ledger.active
        projected = self.ledger.value["consumed"] - getattr(self, "study_base", active["base_consumed"]) + (
            self.ledger.clock() - active["last_time"] + seconds) * (active["rate"] + .01) / 3600
        if "maximum_units" in self.spec and projected >= self.spec["maximum_units"]:
            self.ledger.value["budget_stopped"] = True
            self.ledger.save()
            raise BudgetStop("TRPO smoke allowance reached; no automatic retry")
        self.ledger.guard(seconds)

    def tick(self):
        super().tick()
        self.guard_allowance(self.spec["reserve_seconds"])
        self.last_snapshot_meter = self.last_meter  # Replace generic overwrite snapshots.
        if self.allocated and time.monotonic() - self.last_snapshot >= self.spec["snapshot_seconds"]:
            self.last_snapshot = time.monotonic()
            self.guard_allowance(30 + self.spec["reserve_seconds"])
            target = self.output / f"checkpoint-{len(self.snapshots):03d}.tar.gz"
            try:
                self.short(["download", "-s", self.session,
                            "/content/research-checkpoint.tar.gz", str(target)], 30)
            except Exception:
                return  # The first durable checkpoint may not yet exist.
            self.snapshots.append(str(target))
            self.ledger.active["retrieved"].append(str(target))
            self.ledger.save()

    def operation(self, args, timeout):
        self.guard_allowance(timeout + self.spec["reserve_seconds"])
        return super().operation(args, timeout)

    def setup_operation(self, script, timeout):
        """Retry only idempotent kernel inspection or pinned package setup."""
        if script not in ("check_colab_kernel.py", "install_colab_bootstrap.py"):
            raise ValueError("only idempotent pre-worker setup may retry")
        args = ["exec", "-s", self.session, "--timeout", str(timeout), "-f",
                str(self.root / "scripts" / script)]
        try:
            self.operation(args, timeout)
        except TransportLost:
            log = self.state / self.session / "exec-output.txt"
            log.rename(log.with_name(script + ".transport-failure.txt"))
            self.ledger.active.setdefault("setup_retries", []).append(script)
            self.ledger.save()
            self.tick()
            self.operation(args, timeout)

    def run_smoke(self, dataset, *, reviewed_bootstrap_fix=False):
        self.spec = self.configuration()
        if self.accelerator != "CPU":
            raise ValueError("fixed CPU smoke allocation required")
        dataset = Path(dataset)
        payload = self.validate_input(json.loads(dataset.read_text()))
        source = repository_state(self.root)
        if not source["revision"] or source["dirty"]:
            raise ValueError("clean committed smoke source required")
        source_hash = source_identity()
        if not self.ledger.provider_limits and self.ledger.value.get("minimum_account_balance", 0) < 150:
            raise BudgetStop("persisted account floor150 required")
        if type(reviewed_bootstrap_fix) is not bool:
            raise ValueError("explicit bootstrap review flag required")
        reviewed = None
        if reviewed_bootstrap_fix:
            from rl_stocks.runtime.colab.trpo_smoke_review import REVIEW_CLAIM, review
            reviewed = review(self.root, self.ledger)
        self.preflight(payload)
        claim = self.root / (REVIEW_CLAIM if reviewed else self.spec["claim"])
        if claim.exists():
            raise ValueError("smoke allocation already claimed; no automatic retry")
        for command in ("usage", "new", "exec", "upload", "download", "stop", "sessions", "status"):
            self.short([command, "--help"])
        version, usage = self.short(["version"]), self.meter()
        if (self.ledger.value["budget_stopped"] or usage.assignments or usage.rate
                or (not self.ledger.provider_limits and (usage.balance <= self.ledger.account_teardown_balance
                or self.ledger.value["consumed"] >= self.ledger.value["working_limit"]))
                or any(a["status"] != "stopped" for a in self.ledger.value["attempts"])):
            raise BudgetStop("reviewed ledger and healthy idle account required before claim")
        self.output = self.root / "artifacts/colab" / self.session
        self.output.mkdir(parents=True, exist_ok=False)
        upload = self.prepare_input(dataset, self.output / "upload.tar.gz", source)
        binding = {"session": self.session, "source": source, "source_hash": source_hash,
                   "dataset": digest(payload), "upload_sha256": checksum(upload),
                   "runtime_sha256": self.runtime_sha256, "execution_review": reviewed,
                   "training": self.training_performed, "admission": self.admission_record(),
                   "automatic_retry": False, "performance_allocation": False}
        with claim.open("x") as stream:
            json.dump(binding, stream, sort_keys=True)
        active = self.ledger.begin(self.session, usage, timeout_seconds=self.spec.get("timeout_seconds", 7200))
        self.study_base = reviewed["original_study_base"] if reviewed else active["base_consumed"]
        active.update(accelerator="CPU", kind=self.kind, protocol=binding,
                      cli_version=version.strip())
        self.ledger.save()
        self.last_meter = time.monotonic()
        self.last_snapshot = time.monotonic()
        self.snapshots = []
        retrieved = False
        clean = False
        archive = self.output / "artifacts.tar.gz"

        def interrupted(signum, frame):
            raise KeyboardInterrupt()

        previous = {s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            self.operation(["new", "-s", self.session], 180)
            self.allocated = True
            active["status"] = "active"
            self.ledger.save()
            try:
                self.ledger.observe(self.meter())
            except Exception as error:
                active["metering_unreliable"] = True
                self.ledger.value["budget_stopped"] = True
                self.ledger.save()
                raise BudgetStop("post-allocation metering failed; teardown required") from error
            self.last_meter = time.monotonic()
            self.tick()
            if "CPU" not in self.short(["status", "-s", self.session]).upper():
                raise RuntimeError("owned CPU allocation not verified")
            self.setup_operation("check_colab_kernel.py", 60)
            kernel = self.output / "kernel.json"
            if not self.retrieve("/content/task-reference-kernel.json", kernel):
                raise RuntimeError("default kernel inspection retrieval failed")
            if json.loads(kernel.read_text())["python"][:2] != [3, 13]:
                raise RuntimeError("actual Colab Python changed; align project before installation")
            self.operation(["upload", "-s", self.session, str(upload),
                            "/content/research-upload.tar.gz"], 120)
            self.setup_operation("install_colab_bootstrap.py", 180)
            window = execution_window(active["deadline"] - self.ledger.clock(),
                                      self.spec["preferred_execution_seconds"],
                                      self.spec["reserve_seconds"] + 10)
            deadline = time.monotonic() + window
            try:
                self.operation(["exec", "-s", self.session, "--timeout", str(window),
                                "--env", "RL_ALLOCATION_DEADLINE=" + str(active["deadline"]),
                                *self.worker_options, "-f", str(self.root / self.worker_script)], window)
            except TransportLost:
                # A failed output stream does not authorize another worker or allocation.
                active["awaiting_same_worker_export"] = True
                self.ledger.save()
                while True:
                    self.tick()
                    if time.monotonic() + 20 >= deadline:
                        raise TimeoutError("same worker export deadline reached") from None
                    self.guard_allowance(20 + self.spec["reserve_seconds"])
                    if export_ready(self.root, self.session):
                        break
                    time.sleep(5)
            retrieved = self.retrieve("/content/research-artifacts.tar.gz", archive)
            if not retrieved:
                raise RuntimeError("bounded artifact retrieval exhausted")
        except BudgetStop:
            self.ledger.value["budget_stopped"] = True
            self.ledger.save()
            raise
        finally:
            for s in previous:
                signal.signal(s, signal.SIG_IGN)
            try:
                if self.allocated and not retrieved:
                    try:
                        self.retrieve("/content/research-artifacts.tar.gz",
                                      self.output / "partial-artifacts.tar.gz")
                    except Exception:
                        pass
                clean = self.cleanup()
                summary = {"session": self.session, "cleanup_verified": clean,
                           "training_verified": False, "measured_units": active["measured"],
                           "estimated_units": active["estimated"], "charged_units": active["charged"],
                           "project_units": self.ledger.value["consumed"],
                           "remaining_project_units": self.ledger.remaining_project_units,
                           "retrieved": active["retrieved"], "binding": binding}
                (self.output / "summary.json").write_bytes(canonical(summary))
                print(json.dumps(summary), flush=True)
            finally:
                for s, handler in previous.items():
                    signal.signal(s, handler)
        if not clean:
            raise RuntimeError("owned session cleanup not verified; see persisted recovery ID")
        proof = self.accept_artifacts(archive, self.output / "retrieved", source=source,
                       source_hash=source_hash, dataset=payload)
        (self.output / "acceptance.json").write_bytes(canonical(proof))
        active["artifacts_verified"] = True
        active["training_verified"] = self.training_performed
        self.ledger.save()
        summary["artifacts_verified"] = True
        summary["training_verified"] = self.training_performed
        (self.output / "summary.json").write_bytes(canonical(summary))
        return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--cli-python", required=True)
    parser.add_argument("--reviewed-bootstrap-fix", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    with (root / ".runtime/allocation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        TrpoSmokeJob(root, args.cli_python, "CPU").run_smoke(
            args.dataset, reviewed_bootstrap_fix=args.reviewed_bootstrap_fix)


if __name__ == "__main__":
    main()
