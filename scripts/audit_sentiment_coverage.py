"""Run one bounded news access probe or inspect local SEC master indexes."""

import argparse
import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.data.providers.sentiment_coverage import alpaca, sec
from rl_stocks.evaluation.exposure_attribution import EVALUATION, STUDY
from rl_stocks.inference.bundle import checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["sec", "alpaca"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = STUDY / "evaluation.json"
    if args.output.exists() or checksum(path) != EVALUATION:
        raise ValueError("use a fresh destination and original stock universe")
    stocks = set(json.loads(path.read_bytes())["constant_long"]["stock_excess_by_symbol"])
    result = sec("data/raw", stocks) if args.source == "sec" else alpaca(stocks)
    result.update(universe_source_sha256=EVALUATION, training_performed=False, retired_test_access=False)
    write_once(args.output, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(args.source, result.get("total", result.get("returned_rows")))


if __name__ == "__main__":
    main()
