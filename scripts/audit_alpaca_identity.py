"""Inspect the saved Alpaca SIP panel for dated identifiers usable in an SEC join."""

import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.inference.bundle import checksum

YAHOO = Path("results/earnings-identity-2026-12-26/price-fields.json")
ALPACA = Path("results/universe-expansion-2026-10-17/alpaca-audit.json")
OUTPUT = Path("results/earnings-identity-2026-12-27/alpaca-fields.json")


def snapshot(path):
    if checksum(path / "snapshot.json") != path.name:
        raise ValueError("Alpaca source changed")
    return json.loads((path / "snapshot.json").read_bytes())


def inventory(part, symbol, window):
    request = part["provenance"]["request"]
    raw = part["raw_source"]["data"]
    if (part["provenance"]["capabilities"]["provider"] != "alpaca"
            or set(raw) != {symbol} or request["symbol"] != symbol):
        raise ValueError("unmatched Alpaca instrument")
    start, end = window
    records = [r for r in raw[symbol] if start <= r["timestamp"][:10] <= end]
    bars = [b for b in part["bars"] if start <= b["session"] <= end]
    sessions = [b["session"] for b in bars]
    if (not sessions or sorted(set(sessions)) != sessions
            or [r["timestamp"][:10] for r in records] != sessions
            or any(r["symbol"] != symbol for r in records + bars)):
        raise ValueError("unaligned symbol or trading date")
    return sessions, dict(request=set(request), source=set(part["raw_source"]),
                          daily=set().union(*records), normalized=set().union(*bars))


def audit():
    if (checksum(ALPACA) != "76a10b535749e6f38991605b467ebed0617a00c8e4877477bb491f7da84f9541"
            or checksum(YAHOO) != "a4b2ffdb9ab0efb4824a8caaa0321004a7b0f9006649620049e0527891681ea5"):
        raise ValueError("original receipts required")
    panel = json.loads(YAHOO.read_bytes())
    root = Path(json.loads(ALPACA.read_bytes())["snapshot"])
    source = snapshot(root)
    parts = source["raw_source"]["immutable_parts"]
    if parts != source["provenance"]["parts"] or len(set(parts)) != len(parts):
        raise ValueError("inconsistent Alpaca part list")
    del source
    fields, symbols = {}, {}
    for key in parts:
        part = snapshot(root.parent / key)
        symbol = part["provenance"]["request"]["symbol"]
        if symbol not in panel["symbols"]:
            continue
        dates, names = inventory(part, symbol, panel["window"])
        if symbol in symbols:
            raise ValueError("duplicate issuer candidate")
        for name, values in names.items():
            fields.setdefault(name, set()).update(values)
        symbols[symbol] = dict(snapshot=key, sessions=len(dates))
    if symbols.keys() != panel["symbols"].keys():
        raise ValueError("incomplete original panel")
    return dict(yahoo_sha256=checksum(YAHOO), alpaca_sha256=checksum(ALPACA),
                window=panel["window"], symbols=symbols, parts_verified=len(parts),
                field_inventory={k: sorted(v) for k, v in fields.items()},
                training_performed=False, retired_test_access=False, model_inputs_enabled=False,
                historical_price_link_verified=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2)+"\n").encode())
