"""Derived PanelDataset v2 cache built from an existing dataset.json."""

from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum

SCHEMA = "panel-dataset-v2"
RETIRED_START = "2024-01-01"
ARRAYS = ("prices.npy", "features.npy", "masks.npy", "cash_rate.npy")
ROOT = Path(__file__).resolve().parents[3]


def _utc_ns(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return int(stamp.timestamp() * 1_000_000_000)


def _collect(data):
    bars = {}
    features = {}
    atr = {}
    splits = {}
    for episode in data["episodes"].values():
        symbol = episode["symbol"]
        for bar, row, value in zip(episode["bars"], episode["features"], episode["atr"]):
            session = bar["session"]
            if session >= RETIRED_START:
                raise ValueError("retired 2024+ bars stay closed")
            key = (symbol, session)
            bars[key] = bar
            features[key] = row
            atr[key] = value
            splits.setdefault(symbol, set()).add(episode["split"])
    symbols = sorted({symbol for symbol, _ in bars})
    sessions = sorted({session for _, session in bars})
    return bars, features, atr, symbols, sessions, splits


def build_panel(dataset, output=None):
    dataset = Path(dataset)
    data = read_dataset(dataset)
    source = dataset.name
    bars, features, atr, symbols, sessions, splits = _collect(data)
    names = list(data["names"])
    t_count, n_count, f_count = len(sessions), len(symbols), len(names)
    prices = np.full((t_count, n_count, 6), np.nan, dtype=np.float64)
    feature_tensor = np.full((t_count, n_count, f_count), np.nan, dtype=np.float32)
    masks = np.zeros((t_count, n_count, 3), dtype=bool)
    cash_rate = np.zeros(t_count, dtype=np.float64)
    session_index = {session: i for i, session in enumerate(sessions)}
    symbol_index = {symbol: i for i, symbol in enumerate(symbols)}
    rows = []
    tradable = set(data["manifest"].get("evaluation_symbols") or data["manifest"]["universe"])
    for (symbol, session), bar in bars.items():
        t, n = session_index[session], symbol_index[symbol]
        prices[t, n] = (bar["open"], bar["high"], bar["low"], bar["close"],
                        bar["dividend"], bar["split"])
        feature_tensor[t, n] = np.asarray(features[(symbol, session)], dtype=np.float32)
        masks[t, n] = (True, True, symbol in tradable)
        rows.append({
            "symbol": symbol,
            "session": session,
            "open": bar["open"],
            "high": bar["high"],
            "low": bar["low"],
            "close": bar["close"],
            "volume": bar["volume"],
            "dividend": bar["dividend"],
            "split": bar["split"],
            "open_time": bar["open_time"],
            "event_time": bar["event_time"],
            "available_time": bar["available_time"],
            "available_time_ns": _utc_ns(bar["available_time"]),
            "atr": atr[(symbol, session)],
        })
    rows.sort(key=lambda row: (row["session"], row["symbol"]))
    output = Path(output) if output is not None else ROOT / "data/panels"
    staging = output / ".building"
    if staging.exists():
        for path in staging.iterdir():
            path.unlink()
    else:
        staging.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, staging / "bars.parquet", compression="zstd")
    np.save(staging / "prices.npy", prices)
    np.save(staging / "features.npy", feature_tensor)
    np.save(staging / "masks.npy", masks)
    np.save(staging / "cash_rate.npy", cash_rate)
    files = {name: checksum(staging / name) for name in ("bars.parquet", *ARRAYS)}
    manifest = {
        "schema": SCHEMA,
        "source_dataset": source,
        "source_schema": data["schema"],
        "sessions": sessions,
        "symbols": symbols,
        "feature_names": names,
        "splits": data["manifest"]["splits"],
        "evaluation_symbols": list(data["manifest"].get("evaluation_symbols")
                                   or data["manifest"]["universe"]),
        "retired_test_closed": True,
        "cash_rate": "unused zeros; T-bill cash is out of scope",
        "files": files,
        "shapes": {
            "prices": list(prices.shape),
            "features": list(feature_tensor.shape),
            "masks": list(masks.shape),
            "cash_rate": list(cash_rate.shape),
        },
        "closed_studies_read": "dataset.json",
    }
    identity = digest(manifest)
    destination = output / identity
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "bars.parquet", *ARRAYS):
        target = destination / name
        payload = canonical(manifest) if name == "manifest.json" else (staging / name).read_bytes()
        if target.exists():
            if target.read_bytes() != payload:
                raise ValueError("immutable panel collision/corruption")
        else:
            target.write_bytes(payload)
    for path in staging.iterdir():
        path.unlink()
    staging.rmdir()
    return destination


def read_panel(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest.get("schema") != SCHEMA or digest(manifest) != path.name:
        raise ValueError("panel identity mismatch")
    for name, expected in manifest["files"].items():
        if checksum(path / name) != expected:
            raise ValueError("panel checksum mismatch: " + name)
    arrays = {name.removesuffix(".npy"): np.load(path / name, mmap_mode="r") for name in ARRAYS}
    return manifest, arrays, pq.read_table(path / "bars.parquet")

