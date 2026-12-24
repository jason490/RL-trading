"""Verify accepted supervised artifacts before scoring any replay."""

import argparse
import inspect
import json
from pathlib import Path

from rl_stocks.core.contracts import canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum


def evaluate_session(*, evaluate, verify, spec, directory, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.session / "retrieved/artifacts"
    accepted = json.loads((args.session / "acceptance.json").read_text())
    summary = json.loads((args.session / "summary.json").read_text())
    binding = summary["binding"]
    if (not accepted["cleanup_verified"] or not summary["training_verified"]
            or not summary["cleanup_verified"] or not summary["artifacts_verified"]
            or accepted["archive_sha256"] != checksum(args.session / "artifacts.tar.gz")
            or accepted["session"] != args.session.name or summary["session"] != args.session.name
            or binding["dataset"] != spec.PAYLOAD or binding["runtime_sha256"] != spec.PROTOCOL
            or binding["session"] != args.session.name):
        raise ValueError("verified supervised session required")
    base = spec.ROOT / "data/datasets"
    payload = read_dataset(base / spec.PAYLOAD)
    complete = verify(folder, payload, binding["source"], binding["source_hash"])
    if complete != accepted["completion"]:
        raise ValueError("accepted predictions or provenance changed")
    result = evaluate(read_dataset(base / spec.protocol()["dataset"]), payload, folder / directory)
    result.update(protocol_sha256=spec.PROTOCOL, dataset=spec.protocol()["dataset"], payload=spec.PAYLOAD,
                  session=summary["session"], training_source=binding["source"],
                  evaluation_sha256=checksum(Path(inspect.getfile(evaluate))),
                  acceptance_sha256=checksum(args.session / "acceptance.json"),
                  model_files=complete["files"], python=complete["python"],
                  cleanup_verified=summary["cleanup_verified"],
                  usage={k: v for k, v in summary.items() if k.endswith("_units")})
    write_once(args.output, canonical(result))
    print(json.dumps(result["gates"]))
