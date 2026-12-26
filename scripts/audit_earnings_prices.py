"""Check whether the retained price files carry historical identifiers for SEC joins."""

import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.horizon_spec import protocol

SEC = Path("results/sentiment-coverage-2026-12-25/sec.json")
ROOT = Path("data/raw/universe-expansion")
OUTPUT = Path("results/earnings-identity-2026-12-26/price-fields.json")


def snapshot(key):
    path = ROOT / key / "snapshot.json"
    if checksum(path) != key:
        raise ValueError("changed source snapshot")
    return json.loads(path.read_bytes())


def main():
    dataset = protocol()["dataset"]
    manifest = read_dataset(Path("data/datasets") / dataset)["manifest"]
    if checksum(SEC) != "1755e13097d024c1b0773ea417f4e9d12850eae9a515250dbd1869b37cc73e3a":
        raise ValueError("original SEC panel required")
    stocks = set(json.loads(SEC.read_bytes())["candidate_ciks"])
    if len(stocks) != 22 or not stocks.issubset(manifest["evaluation_symbols"]):
        raise ValueError("original stock panel required")
    combined = snapshot(manifest["snapshot"])
    parts = combined["raw_source"]["immutable_parts"]
    if (len(set(parts)) != len(parts) or parts != manifest["provenance"]["parts"]
            or parts != combined["provenance"]["parts"]):
        raise ValueError("source inventory mismatch")
    del combined
    rows, fields = {}, {name: set() for name in ("request", "source", "daily", "normalized")}
    for key in parts:
        part = snapshot(key)
        request = part["provenance"]["request"]
        symbol = request["symbol"]
        if symbol not in stocks:
            continue
        source, = part["raw_source"]
        if (source["symbol"] != symbol or symbol in rows
                or part["provenance"]["capabilities"]["provider"] != "yahoo"):
            raise ValueError("unique matched Yahoo source required")
        fields["request"].update(request)
        fields["source"].update(source)
        raw = [r for r in source["rows"] if "2016-01-01" <= r["date"][:10] <= "2020-12-02"]
        bars = [b for b in part["bars"] if "2016-01-01" <= b["session"] <= "2020-12-02"]
        dates = [b["session"] for b in bars]
        if (not bars or dates != sorted(set(dates)) or any(b["symbol"] != symbol for b in bars)
                or [r["date"][:10] for r in raw] != dates):
            raise ValueError("unmatched source sessions")
        for r, b in zip(raw, bars, strict=True):
            fields["daily"].update(r)
            fields["normalized"].update(b)
        rows[symbol] = dict(snapshot=key, sessions=len(bars))
    if set(rows) != stocks:
        raise ValueError("incomplete stock coverage")
    report = dict(dataset=dataset, combined_snapshot=manifest["snapshot"], inventory_sha256=checksum(SEC),
                  window=["2016-01-01", "2020-12-02"], symbols=rows, parts_verified=len(parts),
                  field_inventory={k: sorted(v) for k, v in fields.items()},
                  historical_price_link_verified=False, model_inputs_enabled=False,
                  training_performed=False, retired_test_access=False)
    write_once(OUTPUT, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
