"""Reproduce issuer evidence and feasible trading dates from the frozen source checks."""

from datetime import datetime
import json
from pathlib import Path

from audit_earnings_identity import BASE, OUTPUT, PILOT
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.data.providers.sec.earnings import original_reader
from rl_stocks.data.providers.sec.earnings_pairs import (
    compare_periods, guidance_period, review_pair, trade_dates, wording,
)
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.horizon_spec import protocol

INPUTS = {
    OUTPUT / "annual.json": "71c39dd354f7b8d6a9684136490eed3ce882abd6d257c519fb6ce074042d3727",
    OUTPUT / "previous.json": "eccc08a9c909f2acb5db2794f1717d843712256596affdabc383d5d0ba08e18b",
    BASE / "earnings.json": PILOT,
}


def inspect(path, expected):
    if checksum(path) != expected:
        raise ValueError("source review changed")
    data = json.loads(path.read_bytes())
    fetch = original_reader(Path("data/raw/sec-filings"), {}, accepted=data["sources"])
    selected = {}
    for case in data["cases"]:
        annual = "primary" in case
        url = case["primary"] if annual else case["exhibit"]
        if not url:
            continue
        symbol = case["symbol"]
        if symbol in selected:
            raise ValueError("duplicate release requires review")
        source = fetch(url, case)
        selected[symbol] = dict(case, **wording(*source, symbol, annual=annual))
        if not annual:
            selected[symbol]["guidance"] = guidance_period(*source, symbol)
    return selected


def main():
    annual, previous, current = (inspect(path, sha) for path, sha in INPUTS.items())
    if not (len(annual) == 4 and annual.keys() == previous.keys() == current.keys()):
        raise ValueError("complete paired pilot required")
    dataset = protocol()["dataset"]
    panel = training_window(read_dataset(Path("data/datasets") / dataset), original_panel_only=True)
    schedules = {e["symbol"]: [(datetime.fromisoformat(b["available_time"]), datetime.fromisoformat(b["open_time"]))
                               for b in e["bars"]] for e in panel["episodes"].values() if e["symbol"] in current}
    pairs = []
    for symbol, event in sorted(current.items()):
        pair = review_pair(annual[symbol], previous[symbol], event)
        pair["current"]["trading_dates"] = trade_dates(event, schedules[symbol])
        pairs.append(pair)
    report = dict(inputs={str(p): sha for p, sha in INPUTS.items()}, pairs=pairs, calendar_dataset=dataset,
                  first_publication_verified=False, sentiment_scored=False, training_performed=False,
                  development_evaluated=False, retired_test_access=False)
    original = OUTPUT / "pairs.json"
    write_once(original, (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    earlier = OUTPUT / "earlier.json"
    sha = "f76774b8dcdfa1c4178a84cb06529c70eea1aed741ff9c0cbceae4a484542e85"
    extra = inspect(earlier, sha)
    unresolved = {p["symbol"] for p in pairs if not p["previous"]["evidence"]}
    if extra.keys() != unresolved:
        raise ValueError("only unresolved previous releases may be supplemented")
    supplement = []
    for symbol, evidence in extra.items():
        pair = review_pair(evidence, previous[symbol], current[symbol])
        if evidence["event_accession"] != pair["previous"]["accession"]:
            raise ValueError("wrong previous release")
        supplement.append(dict(symbol=symbol, cik=pair["cik"], previous=pair["previous"]))
    receipt = dict(original_sha256=checksum(original), earlier_sha256=sha, supplement=supplement,
                   historical_price_link_verified=False, model_inputs_enabled=False)
    write_once(OUTPUT / "supplement.json", (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    periods = {s: compare_periods(previous[s]["guidance"], current[s]["guidance"]) for s in sorted(current)}
    timing = dict(original_sha256=checksum(original), comparisons=periods, sentiment_scored=False,
                  returns_examined=False, training_performed=False)
    write_once(OUTPUT / "guidance.json", (json.dumps(timing, sort_keys=True, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
