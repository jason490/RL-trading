"""Look for earlier annual-report evidence for every exhibit in the frozen pilot."""

import argparse
import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.data.providers.sec.download import identity
from rl_stocks.data.providers.sec.earnings import index_url, inspect_annual, original_reader
from rl_stocks.data.providers.sec.html_stock_type import inspect_html_stock
from rl_stocks.data.providers.sec.master import read_master
from rl_stocks.inference.bundle import checksum

BASE = Path("results/sentiment-coverage-2026-12-25")
OUTPUT = Path("results/earnings-identity-2026-12-26")
PILOT = "9f27ee1d5c24d0695944aae68f3bdcebf99b0f1f5125ce9024004878d1d7787b"


def select(earlier=False):
    if checksum(BASE / "earnings.json") != PILOT:
        raise ValueError("original exhibit review required")
    pilot = json.loads((BASE / "earnings.json").read_bytes())
    if checksum(BASE / "sec.json") != pilot["coverage_sha256"]:
        raise ValueError("original master inventory required")
    inventory = json.loads((BASE / "sec.json").read_bytes())
    events = {e["cik"]: e for e in pilot["cases"] if e["exhibit"]}
    if earlier:
        # Only the Apple release lacked a visible venue in the first paired review.
        pairs = OUTPUT / "pairs.json"
        if checksum(pairs) != "3365833021c695a138a94fd9573308daea4ac47371b6a40aceb6fe0a728d20a2":
            raise ValueError("first paired review required")
        missing = [r for r in json.loads(pairs.read_bytes())["pairs"] if not r["previous"]["exchange"]]
        previous = OUTPUT / "previous.json"
        if checksum(previous) != json.loads(pairs.read_bytes())["inputs"][str(previous)]:
            raise ValueError("original previous releases required")
        keys = {r["previous"]["accession"] for r in missing}
        events = {e["cik"]: e for e in json.loads(previous.read_bytes())["cases"] if e["accession"] in keys}
    year = 2016 if earlier else 2017
    rows = []
    for quarter in range(1, 5):
        sha = inventory["master_hashes"][f"{year}q{quarter}"]
        master = Path("data/raw/sec-masters") / sha / "archive.zip"
        for r in read_master(master, sha, set(events), forms={"10-K"})["records"]:
            event = events[r["cik"]]
            rows.append(dict(r, symbol=event["symbol"], master_sha256=sha,
                             event_accession=event["accession"], event_filed=event["filed"],
                             event_available_time=event["available_time"]))
    if (len(rows) != len(events) or {r["cik"] for r in rows} != set(events)
            or len(events) != (1 if earlier else 4)):
        raise ValueError("exactly one annual filing per pilot company required")
    return sorted(rows, key=lambda r: r["symbol"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--earlier", action="store_true", help="check 2016 for the unresolved prior release")
    args = parser.parse_args()
    output = OUTPUT / ("earlier.json" if args.earlier else "annual.json")
    stop = OUTPUT / (output.stem + "-stop.json")
    if args.collect and (output.exists() or stop.exists()):
        raise ValueError("closed collection")
    rows = select(args.earlier)
    accepted = None if args.collect else json.loads(output.read_bytes())["sources"]
    cache = Path("data/raw/sec-filings")
    user_agent = identity() if args.collect else None
    sources, cases = {}, []

    fetch = original_reader(cache, sources, accepted=accepted, user_agent=user_agent)

    report = dict(pilot_sha256=PILOT, cases=cases, sources=sources, historical_price_link_verified=False,
                  training_performed=False, model_inputs_enabled=False, retired_test_access=False)
    for row in rows:
        case = dict(row)
        cases.append(case)
        try:
            case.update(inspect_annual(*fetch(index_url(row, form="10-K"), row), row))
            case["review"] = inspect_html_stock(*fetch(case["primary"], row), symbol=row["symbol"])
        except (ValueError, OSError) as error:
            if args.collect:
                write_once(stop, (json.dumps(dict(report, reason=str(error)), indent=2) + "\n").encode())
            raise
        print(row["symbol"], case["available_time"], case["review"]["explicit_ticker_clause_hint"], flush=True)
    write_once(output, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
