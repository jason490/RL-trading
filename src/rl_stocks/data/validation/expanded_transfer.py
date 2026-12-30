"""Qualify November's 22 snapshots for frozen, training-window replay only."""

from collections import Counter
from dataclasses import asdict
from datetime import date, timedelta
import json

from rl_stocks.core.contracts import Request
from rl_stocks.data.storage.immutable import load
from rl_stocks.data.universe.config import SECTORS, read_universe
from rl_stocks.data.validation.bars import exchange_sessions, timestamp
from rl_stocks.data.validation.historical import audit_history
from rl_stocks.features.registry.assemble import NAMES, assemble
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_spec import ROOT

PROTOCOL = "a7e9154410b1dead5bf091cff9a590f03d69742ebee4fdca8b4a3362e0e46c1e"
RECEIPT = ROOT / "results/stock-context-expansion-2026-11-08/acquisition.json"


def protocol():
    path = ROOT / "configs/experiments/expanded_transfer.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed stock transfer audit required")
    spec = json.loads(path.read_bytes())
    if checksum(RECEIPT) != spec["receipt"]:
        raise ValueError("November acquisition changed")
    return spec


def qualify(bars, raw, symbol, reference, exchange):
    """Validate provider units and timestamps before returning any causal inputs."""
    if not bars or any(b.symbol != symbol for b in bars):
        raise ValueError("single instrument snapshot required")
    if [b.session for b in bars] != [d for d in exchange if d >= bars[0].session]:
        raise ValueError("coverage gap inside history")
    audit = audit_history(bars, raw, [symbol], [b.session for b in bars])["records"][0]
    for b in bars:
        if (b.open_time, b.event_time, b.available_time) != reference.get(b.session):
            raise ValueError("session does not match benchmark timestamps")
    if any(timestamp(before.available_time) >= timestamp(after.open_time)
           for before, after in zip(bars, bars[1:])):
        raise ValueError("late source observation")
    rows, names = assemble(bars)
    if names != list(NAMES) or [r["bar"] for r in rows] != list(range(49, len(bars))) or not rows:
        raise ValueError("missing or discontinuous indicators")
    episode = dict(split="train", symbol=symbol, bars=[asdict(bars[r["bar"]]) for r in rows],
                   features=[r["values"] for r in rows], atr=[r["atr"] for r in rows])
    return episode, dict(first=bars[0].session, last=bars[-1].session, raw_rows=len(bars),
                         indicator_rows=len(rows), dividends=len(audit["dividends"]),
                         source_splits=len(audit["source_splits"]), normalized_split_factor=1.)


def load_additions(known, spy):
    spec = protocol()
    report = json.loads(RECEIPT.read_bytes())
    path = ROOT / report["universe"]
    if checksum(path) != spec["universe_sha256"] or report["universe_sha256"] != spec["universe_sha256"]:
        raise ValueError("universe changed")
    expected = {s["symbol"]: s["sector"] for s in read_universe(path)["instruments"] if s["kind"] == "stock"}
    records = report["stocks"]
    names = {r["symbol"] for r in records}
    if (len(records) != 22 or len(names) != 22 or names & set(known)
            or any(expected.get(r["symbol"]) != r["sector"] for r in records)
            or Counter(r["sector"] for r in records) != Counter({s: 2 for s in SECTORS})):
        raise ValueError("two new stocks per retrospective group required")
    end = spec["complete"][1]
    calendar = exchange_sessions(Request(start=date(2010, 1, 1), end=date.fromisoformat(end)+timedelta(days=1)))
    if ([b.session for b in spy] != calendar or any(b.symbol != "SPY" for b in spy)):
        raise ValueError("complete SPY source calendar required")
    reference = {b.session: (b.open_time, b.event_time, b.available_time) for b in spy}
    episodes, coverage = {}, {}
    for record in records:
        symbol = record["symbol"]
        snapshot = ROOT / record["path"]
        if (record["snapshot_sha256"] != snapshot.name or record["status"] != "retrieved"
                or record["missing_inside_observed_range"] or record["last"] < end):
            raise ValueError("incomplete acquisition receipt")
        original, _ = load(snapshot)
        if len(original) != record["rows"] or original[0].session != record["first"]:
            raise ValueError("unexpected instrument history")
        bars = [b for b in original if b.session <= end]
        parts = json.loads((snapshot/"snapshot.json").read_bytes())["raw_source"]
        raw = [{**p, "rows": [r for r in p["rows"] if r["date"][:10] <= end]} for p in parts]
        episode, audit = qualify(bars, raw, symbol, reference, calendar)
        episodes[symbol+"-train-0"] = episode
        coverage[symbol] = dict(audit, sector=record["sector"], snapshot=snapshot.name)
    return episodes, coverage
