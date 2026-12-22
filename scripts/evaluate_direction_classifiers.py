"""Replay accepted supervised predictions against the original holding paths."""

import argparse
import json
from pathlib import Path

from rl_stocks.core.contracts import canonical
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.direction_classifiers import evaluate
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.direction import verify
from rl_stocks.training.supervised.direction_data import PAYLOAD, PROTOCOL, ROOT, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
            or binding["dataset"] != PAYLOAD or binding["runtime_sha256"] != PROTOCOL
            or binding["session"] != args.session.name):
        raise ValueError("verified classifier session required")
    base = ROOT / "data/datasets"
    payload = read_dataset(base / PAYLOAD)
    complete = verify(folder, payload, binding["source"], binding["source_hash"])
    if complete != accepted["completion"]:
        raise ValueError("accepted predictions or provenance changed")
    result = evaluate(read_dataset(base / protocol()["dataset"]), payload, folder / "classifiers")
    result.update(protocol_sha256=PROTOCOL, dataset=protocol()["dataset"], payload=PAYLOAD,
                  session=summary["session"], training_source=binding["source"],
                  evaluation_sha256=checksum(ROOT / "src/rl_stocks/evaluation/direction_classifiers.py"),
                  acceptance_sha256=checksum(args.session / "acceptance.json"),
                  model_files=complete["files"], python=complete["python"],
                  cleanup_verified=summary["cleanup_verified"],
                  usage={k: v for k, v in summary.items() if k.endswith("_units")})
    write_once(args.output, canonical(result))
    print(json.dumps(result["gates"]))


if __name__ == "__main__":
    main()
