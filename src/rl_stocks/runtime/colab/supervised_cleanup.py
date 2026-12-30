"""Audit redundant supervised job uploads before removing verified staging files."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

from rl_stocks.core.files import write_once
from rl_stocks.inference.bundle import checksum


MODEL_DIRECTORIES = {
    "breadth-risk": "breadth",
    "direction-classifiers": "classifiers",
    "downside-risk": "downside",
    "eligible-carry": "carry",
    "ema-smi": "momentum",
    "holding-horizon": "horizon",
    "panel-payoffs": "panel",
    "payoff-distribution": "distribution",
    "payoff-trees": "payoff_trees",
    "peer-payoffs": "peer",
    "policy-trees": "policy_trees",
    "position-payoffs": "payoffs",
    "robust-panel": "robust",
    "sector-leads": "sector_leads",
    "session-risk": "session_risk",
    "session-trees": "session_trees",
    "swingtrend": "swing",
    "vix-risk": "vix_risk",
}


def verify_upload(root, folder, binding):
    upload = folder / "upload.tar.gz"
    if upload.is_symlink() or checksum(upload) != binding["upload_sha256"]:
        raise ValueError("upload checksum mismatch")
    revision = binding["source"]["revision"]
    if binding["source"]["dirty"] or len(revision) != 40 or not all(c in "0123456789abcdef" for c in revision):
        raise ValueError("committed source required")
    listing = subprocess.check_output(["git", "ls-tree", "-r", revision], cwd=root).decode()
    blobs = {path: meta.split()[2] for line in listing.splitlines() for meta, path in [line.split("\t", 1)]}
    dataset = root / "data/datasets" / binding["dataset"] / "dataset.json"
    if checksum(dataset) != binding["dataset"]:
        raise ValueError("immutable input changed")
    seen = set()
    with tarfile.open(upload) as archive:
        for member in archive:
            name = member.name
            if not member.isfile() or name in seen:
                raise ValueError("unique regular upload files required")
            seen.add(name)
            raw = archive.extractfile(member).read()
            if name == "dataset.json":
                ok = hashlib.sha256(raw).hexdigest() == binding["dataset"]
            elif name == "source-git.json":
                ok = raw == (folder / name).read_bytes() and json.loads(raw) == binding["source"]
            else:
                blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
                ok = hashlib.sha1(blob).hexdigest() == blobs.get(name)
            if not ok:
                raise ValueError("upload member differs from retained source")
    if not {"dataset.json", "source-git.json", "requirements.lock"} <= seen:
        raise ValueError("incomplete upload")
    return len(seen)


def verify_checkpoint(path, retained, directory, models):
    """Accept only complete subsets of already verified models and a superseded log."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular checkpoint required")
    allowed = {f"artifacts/{directory}/{name}": value for name, value in models.items()}
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name
            if name in seen:
                raise ValueError("duplicate checkpoint entry")
            seen.add(name)
            if member.isdir() and name in ("artifacts", "artifacts/"+directory):
                continue
            if not member.isfile() or name not in {*allowed, "artifacts/bootstrap-log.txt"}:
                raise ValueError("unexpected checkpoint content")
            final = retained / Path(name).relative_to("artifacts")
            if final.is_symlink() or member.size > final.stat().st_size:
                raise ValueError("checkpoint exceeds retained evidence")
            data = archive.extractfile(member).read()
            if name in allowed:
                if hashlib.sha256(data).hexdigest() != allowed[name] or checksum(final) != allowed[name]:
                    raise ValueError("checkpoint model differs")
            elif not final.read_bytes().startswith(data):
                raise ValueError("checkpoint log not superseded")
    if not seen.intersection(allowed):
        raise ValueError("no retained checkpoint models")


def audit(root, report_path):
    report = json.loads(report_path.read_bytes())
    sid = report["session"]
    if not sid.startswith("rl-stocks-cpu-") or Path(sid).name != sid:
        raise ValueError("owned CPU session name required")
    folder = root / "artifacts/colab" / sid
    if folder.resolve() != folder:
        raise ValueError("use original artifact root")
    ledger_path = root / ".runtime/usage-ledger.json"
    ledger = json.loads(ledger_path.read_bytes())
    rows = [a for a in ledger["attempts"] if a["session"] == sid]
    summary = json.loads((folder / "summary.json").read_bytes())
    accepted = json.loads((folder / "acceptance.json").read_bytes())
    binding = summary["binding"]
    if (len(rows) != 1 or rows[0]["status"] != "stopped" or not rows[0]["training_verified"]
            or not rows[0]["artifacts_verified"] or rows[0]["protocol"] != binding
            or not all(s["cleanup_verified"] and s["session"] == sid for s in (report, accepted, summary))
            or not summary["training_verified"] or not summary["artifacts_verified"]
            or report["acceptance_sha256"] != checksum(folder / "acceptance.json")
            or report["payload"] != binding["dataset"] or report["protocol_sha256"] != binding["runtime_sha256"]
            or accepted["archive_sha256"] != checksum(folder / "artifacts.tar.gz")
            or accepted["completion"]["files"] != report["model_files"] or not report["model_files"]):
        raise ValueError("verified training, replay, download and shutdown required")
    subdir = MODEL_DIRECTORIES[rows[0]["kind"]]
    retained = folder / "retrieved/artifacts"
    for name, value in report["model_files"].items():
        if Path(name).name != name or checksum(retained / subdir / name) != value:
            raise ValueError("model verification failed")
    count = verify_upload(root, folder, binding)
    candidates = [folder / "upload.tar.gz"]
    for snapshot in rows[0].get("retrieved", []):
        path = Path(snapshot)
        if path.parent.name != sid or not path.match("checkpoint-[0-9][0-9][0-9].tar.gz"):
            continue
        if path.resolve() != folder / path.name or folder / path.name in candidates:
            raise ValueError("checkpoint must belong to this session")
        verify_checkpoint(path, retained, subdir, report["model_files"])
        candidates.append(folder / path.name)
    progress = root / ".runtime" / sid / "bootstrap-progress.txt"
    if progress.exists():
        if progress.is_symlink() or not (retained / "bootstrap-log.txt").read_bytes().startswith(progress.read_bytes()):
            raise ValueError("partial progress not superseded")
        candidates.append(progress)
    return dict(session=sid, upload_members=count, archive_sha256=accepted["archive_sha256"],
                ledger_sha256=checksum(ledger_path), retained_models=len(report["model_files"]),
                cleanup_verified=True, evaluation_sha256=checksum(report_path),
                staging=[dict(path=str(f.relative_to(root)), bytes=f.stat().st_size, sha256=checksum(f))
                         for f in candidates], logical_bytes=sum(f.stat().st_size for f in candidates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    with (root / ".runtime/allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = audit(root, args.evaluation)
        if args.remove:
            output = args.evaluation.with_name("cleanup.json")
            if output.exists():
                raise ValueError("existing cleanup record")
            for item in receipt["staging"]:
                path = root / item["path"]
                if path.resolve() != path or checksum(path) != item["sha256"]:
                    raise ValueError("staging changed after verification")
            inventory = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
            pending = root / ".runtime" / receipt["session"] / "cleanup-inventory.json"
            write_once(pending, inventory)
            for item in receipt["staging"]:
                (root / item["path"]).unlink()
            write_once(output, inventory)
            pending.unlink()
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
