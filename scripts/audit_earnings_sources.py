"""Small, fixed historical source probe. Never infer earnings dates from index counts."""

import argparse
import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.data.providers.sec.download import identity
from rl_stocks.data.providers.sec.earnings import index_url, inspect_exhibit, inspect_index
from rl_stocks.data.providers.sec.html_source import acquire_filing_html
from rl_stocks.data.providers.sec.master import CURRENT_REPORT_FORMS, read_master
from rl_stocks.inference.bundle import checksum

BASE = Path("results/sentiment-coverage-2026-12-25")
INPUT = "1755e13097d024c1b0773ea417f4e9d12850eae9a515250dbd1869b37cc73e3a"


def select():
    source = BASE / "sec.json"
    if checksum(source) != INPUT:
        raise ValueError("original SEC coverage required")
    data = json.loads(source.read_bytes())
    sha = data["master_hashes"]["2018q1"]
    ids = {data["candidate_ciks"][s]: s for s in sorted(data["candidate_ciks"])[:4]}
    master = Path("data/raw/sec-masters") / sha / "archive.zip"
    rows = read_master(master, sha, ids, forms=CURRENT_REPORT_FORMS)["records"]
    if len(rows) != 12 or {r["cik"] for r in rows} != set(ids):
        raise ValueError("full pilot selection required")
    return sorted([dict(r, symbol=ids[r["cik"]], index=index_url(r)) for r in rows],
                  key=lambda r: (r["symbol"], r["filed"], r["accession"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="allow missing original sources to be downloaded")
    args = parser.parse_args()
    rows = select()
    output = BASE / "earnings.json"
    if args.collect and output.exists():
        raise ValueError("use offline verification for a completed audit")
    accepted = {} if args.collect else json.loads(output.read_bytes())["sources"]
    cache = Path("data/raw/sec-filings")
    user_agent = identity() if args.collect else None
    sources, cases = {}, []

    def fetch(url, row):
        if args.collect:
            path, receipt, _ = acquire_filing_html(cache, url=url, cik=row["cik"],
                                                  accession=row["accession"], user_agent=user_agent)
        else:
            path = cache / accepted[url]["sha256"] / "filing.htm"
            receipt = json.loads((path.parent / "receipt.json").read_bytes())
        if (receipt["source_url"] != url or receipt["cik"] != row["cik"]
                or receipt["accession"] != row["accession"] or path.parent.name != checksum(path)
                or receipt["sha256"] != path.parent.name or path.stat().st_size != receipt["bytes"]):
            raise ValueError("original receipt mismatch")
        sources[url] = {k: receipt[k] for k in ("sha256", "retrieved_utc", "bytes")}
        return path, receipt["sha256"]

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
                write_once(BASE / f"earnings-stop-{row['accession']}.json",
                           (json.dumps(stop, indent=2, sort_keys=True) + "\n").encode())
            raise
        print(row["symbol"], row["filed"], case["items"], bool(case["exhibit"]), flush=True)
    report = dict(cases=cases, sources=sources, coverage_sha256=INPUT, model_inputs_enabled=False,
                  historical_identity_verified=False, training_performed=False, retired_test_access=False)
    write_once(output, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
