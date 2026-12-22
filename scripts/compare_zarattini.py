"""Run the fixed training-only SPY indicator and non-RL direction comparison."""

import argparse
import json
from pathlib import Path
import subprocess

from rl_stocks.core.contracts import canonical
from rl_stocks.core.files import write_once
from rl_stocks.core.provenance import source_identity
from rl_stocks.data.providers.alpaca.intraday import acquire, SOURCE
from rl_stocks.evaluation.zarattini import ROOT, PROTOCOL, compare, context, protocol
from rl_stocks.inference.bundle import checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("fresh output required")
    spec = protocol()
    dataset = ROOT / "data/datasets" / spec["dataset"] / "dataset.json"
    ledger = ROOT / ".runtime/usage-ledger.json"
    protected = (checksum(dataset), checksum(ledger), source_identity())
    daily, coverage = context(acquire(ROOT / "data/raw/zarattini"))
    args.output.mkdir(parents=True, exist_ok=False)
    result = compare(json.loads(dataset.read_text()), daily, args.output)
    if protected != (checksum(dataset), checksum(ledger), source_identity()):
        raise ValueError("dataset, budget or package changed")
    result.update(source=SOURCE, coverage=coverage, dataset=spec["dataset"],
                  protocol_sha256=PROTOCOL, package_sha256=protected[-1],
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   text=True).strip(),
                  training_performed=False, development_evaluated=False,
                  retired_test_access=False, performance_promotion=False, colab_units=0)
    write_once(args.output / "summary.json", canonical(result))
    print(json.dumps({k: v["score"] for k, v in result["arms"].items()}))


if __name__ == "__main__":
    main()
