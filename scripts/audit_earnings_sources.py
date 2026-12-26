"""Small, fixed historical source probe. Never infer earnings dates from index counts."""

import argparse
import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.data.providers.sec.download import identity
from rl_stocks.data.providers.sec.earnings import index_url, inspect_exhibit, inspect_index, original_reader
from rl_stocks.data.providers.sec.master import CURRENT_REPORT_FORMS, read_master
from rl_stocks.inference.bundle import checksum

BASE = Path("results/sentiment-coverage-2026-12-25")
INPUT = "1755e13097d024c1b0773ea417f4e9d12850eae9a515250dbd1869b37cc73e3a"


def select(quarter="2018q1"):
    source = BASE / "sec.json"
    if checksum(source) != INPUT:
        raise ValueError("original SEC coverage required")
    data = json.loads(source.read_bytes())
    sha = data["master_hashes"][quarter]
    ids = {data["candidate_ciks"][s]: s for s in sorted(data["candidate_ciks"])[:4]}
    master = Path("data/raw/sec-masters") / sha / "archive.zip"
    rows = read_master(master, sha, ids, forms=CURRENT_REPORT_FORMS)["records"]
    if len(rows) != {"2017q4": 14, "2018q1": 12}[quarter] or {r["cik"] for r in rows} != set(ids):
        raise ValueError("full pilot selection required")
    return sorted([dict(r, symbol=ids[r["cik"]], index=index_url(r)) for r in rows],
                  key=lambda r: (r["symbol"], r["filed"], r["accession"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="allow missing original sources to be downloaded")
    parser.add_argument("--previous", action="store_true", help="inspect the immediately preceding quarter")
    args = parser.parse_args()
    rows = select("2017q4" if args.previous else "2018q1")
    output = Path("results/earnings-identity-2026-12-26/previous.json") if args.previous else BASE / "earnings.json"
    if args.collect and (output.exists() or any(output.parent.glob(output.stem + "-stop-*.json"))):
        raise ValueError("use offline verification for a completed audit")
    accepted = None if args.collect else json.loads(output.read_bytes())["sources"]
    cache = Path("data/raw/sec-filings")
    user_agent = identity() if args.collect else None
    sources, cases = {}, []

    fetch = original_reader(cache, sources, accepted=accepted, user_agent=user_agent)

    for row in rows:
        case = {k: row[k] for k in ("symbol", "cik", "accession", "filed", "index")}
        cases.append(case)
        try:
            case.update(inspect_index(*fetch(row["index"], row), row))
            if case["exhibit"]:
                case["review"] = inspect_exhibit(*fetch(case["exhibit"], row), row["symbol"])
        except (ValueError, OSError) as error:
            if args.collect:
                stop = dict(cases=cases, sources=sources, selection=rows, reason=str(error),
                            model_inputs_enabled=False, training_performed=False)
                write_once(output.parent / f"{output.stem}-stop-{row['accession']}.json",
                           (json.dumps(stop, indent=2, sort_keys=True) + "\n").encode())
            raise
        print(row["symbol"], row["filed"], case["items"], bool(case["exhibit"]), flush=True)
    report = dict(cases=cases, sources=sources, coverage_sha256=INPUT, model_inputs_enabled=False,
                  historical_identity_verified=False, training_performed=False, retired_test_access=False)
    write_once(output, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
