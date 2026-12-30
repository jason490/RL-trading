"""Freeze checks and closed-study inventory for a later structural rewrite."""

from hashlib import sha256
import json
from pathlib import Path
import re

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.inference.bundle import checksum

ROOT = Path(__file__).resolve().parents[3]
FREEZE_PATH = ROOT / "configs/experiments/structural_prep_freeze.json"
REGISTRY_PATH = ROOT / "results/registry.jsonl"
PROTOCOL_LINK = re.compile(r"configs/experiments/[A-Za-z0-9_.-]+\.json")
HASH64 = re.compile(r"\b[0-9a-f]{64}\b")
PROTOCOL_KEYS = ("protocol", "protocol_sha256", "research_protocol_sha256")
DATASET_KEYS = ("dataset", "dataset_id", "dataset_sha256")


def freeze():
    spec = json.loads(FREEZE_PATH.read_bytes())
    if spec.get("schema") != "structural-prep-freeze-v1":
        raise ValueError("structural prep freeze schema required")
    return spec


def verify_freeze(root=ROOT):
    root = Path(root)
    spec = freeze()
    simulator = spec["simulator"]
    dataset = spec["dataset"]
    protocol = spec["research_protocol"]
    if checksum(root / simulator["path"]) != simulator["sha256"]:
        raise ValueError("frozen simulator source changed")
    if checksum(root / dataset["generation_path"]) != dataset["generation_sha256"]:
        raise ValueError("frozen dataset generation source changed")
    if SimulationConfig().max_holding != simulator["max_holding"]:
        raise ValueError("frozen default simulator required")
    if protocol["seeds"] != [11, 23, 37] or protocol["retired_test_closed"] is not True:
        raise ValueError("frozen research protocol required")
    for item in spec["protocols"].values():
        if checksum(root / item["path"]) != item["sha256"]:
            raise ValueError("frozen protocol hash changed: " + item["path"])
    dataset_dir = root / "data/datasets" / dataset["hash"]
    if dataset_dir.exists() and not (dataset_dir / "dataset.json").is_file():
        raise ValueError("frozen original dataset identity is incomplete")
    return spec


def _load_json(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _walk_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def _protocol_index(root):
    index = {}
    folder = root / "configs/experiments"
    if not folder.is_dir():
        return index
    for path in sorted(folder.glob("*.json")):
        index[checksum(path)] = str(path.relative_to(root))
    return index


def _kind(directory):
    name = directory.name
    if "cleanup" in name:
        return "cleanup"
    if "review" in name or (directory / "review.json").is_file():
        return "review"
    if any(token in name for token in ("smoke", "feasibility", "probe", "audit")):
        return "engineering"
    return "study"


def _status(directory, payloads, readme):
    if not readme:
        return "missing_readme"
    text = readme.lower()
    if any(token in text for token in ("closed", "failed", "0/3")):
        return "closed"
    if "diagnostic" in text or "no fitting" in text:
        return "diagnostic"
    for payload in payloads:
        if payload.get("passed") is False:
            return "closed"
        if payload.get("training_performed") is False:
            return "diagnostic"
    return "recorded"


def study_row(directory, protocol_index):
    directory = Path(directory)
    readme_path = directory / "README.md"
    readme = readme_path.read_text() if readme_path.is_file() else ""
    payloads = []
    for name in ("evaluation.json", "replay.json", "completion.json", "protocol.json",
                 "summary.json", "review.json"):
        payload = _load_json(directory / name)
        if payload is not None:
            payloads.append(payload)
    protocol_sha256 = None
    dataset = None
    training_performed = None
    promotion = False
    for payload in payloads:
        for key, value in _walk_strings(payload):
            if protocol_sha256 is None and key in PROTOCOL_KEYS and isinstance(value, str) and HASH64.fullmatch(value):
                protocol_sha256 = value
            if dataset is None and key in DATASET_KEYS and isinstance(value, str) and HASH64.fullmatch(value):
                dataset = value
            if training_performed is None and key == "training_performed" and isinstance(value, bool):
                training_performed = value
            if key in ("performance_promotion", "promotion") and value is True:
                promotion = True
    protocol_path = None
    links = PROTOCOL_LINK.findall(readme)
    if links:
        protocol_path = links[0]
        linked = directory.parents[1] / protocol_path
        if linked.is_file():
            protocol_sha256 = protocol_sha256 or checksum(linked)
    if protocol_path is None and protocol_sha256 in protocol_index:
        protocol_path = protocol_index[protocol_sha256]
    if dataset is None:
        for payload in payloads:
            for key, value in _walk_strings(payload):
                if key in DATASET_KEYS and isinstance(value, str) and HASH64.fullmatch(value):
                    dataset = value
                    break
            if dataset:
                break
    return {
        "id": directory.name,
        "path": f"results/{directory.name}",
        "has_readme": bool(readme),
        "kind": _kind(directory),
        "status": _status(directory, payloads, readme),
        "protocol_path": protocol_path,
        "protocol_sha256": protocol_sha256,
        "dataset": dataset,
        "training_performed": training_performed,
        "promotion": promotion,
    }


def study_rows(root=ROOT):
    root = Path(root)
    protocol_index = _protocol_index(root)
    rows = [study_row(path, protocol_index)
            for path in sorted((root / "results").iterdir()) if path.is_dir()]
    return rows


def write_registry(root=ROOT, output=None):
    root = Path(root)
    output = Path(output) if output is not None else root / "results/registry.jsonl"
    rows = study_rows(root)
    output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    return rows


def registry_digest(rows):
    encoded = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    return sha256(encoded.encode()).hexdigest()
