"""Build the frozen sector ETF panel without issuer labels or later splits."""

from dataclasses import asdict
from datetime import date, timedelta

import numpy as np

from rl_stocks.core.contracts import Request, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.storage.immutable import load
from rl_stocks.data.universe.config import history_starts, read_universe
from rl_stocks.data.validation.bars import exchange_sessions, timestamp
from rl_stocks.features.sectors.lagged import fields, relative
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import sector_leads_spec as study
from rl_stocks.training.supervised.carry_data import samples


def payoff(entry, exit_bar, decision):
    if (entry.symbol != exit_bar.symbol or entry.session >= exit_bar.session
            or timestamp(decision) >= timestamp(entry.open_time)
            or timestamp(entry.available_time) >= timestamp(exit_bar.open_time)):
        raise ValueError("two strictly later executable opens required")
    return (exit_bar.open+exit_bar.dividend)*exit_bar.split/entry.open - 1


def calendar(data, spec):
    if (data["manifest"]["snapshot"] != spec["snapshot"]
            or data["manifest"]["unverified_override"] is not False):
        raise ValueError("verified source snapshot required")
    spy, = [e for e in data["episodes"].values() if e["split"] == "train"
            and e["symbol"] == spec["benchmark"]]
    dates = [b["session"] for b in spy["bars"]]
    if dates[-1] != spec["through"] or dates != sorted(set(dates)):
        raise ValueError("unmatched SPY training calendar")
    return dates


def align(bars, spec, definitions):
    start = date.fromisoformat(spec["start"])
    end = date.fromisoformat(spec["through"])+timedelta(days=1)
    names = [spec["benchmark"], *spec["extended"]]
    expected = exchange_sessions(Request(symbols=tuple(names), start=start, end=end))
    begins = history_starts(definitions)
    if (sorted(definitions["sector_proxies"].values()) != spec["extended"]
            or definitions["benchmark"] != names[0]):
        raise ValueError("verified ETF identities required")
    result = {s: [] for s in names}
    for b in bars:
        if b.symbol in result and spec["start"] <= b.session <= spec["through"]:
            if (b.provider, b.feed, b.adjustments, b.split) != (
                    "yahoo", "yahoo", "split_adjusted_with_dividends", 1.):
                raise ValueError("single reviewed execution basis required")
            result[b.symbol].append(b)
    for symbol, series in result.items():
        reference = [d for d in expected if d >= begins.get(symbol, spec["start"])]
        if reference != [b.session for b in series]:
            raise ValueError("incomplete exchange calendar for "+symbol)
    return result


def panel_rows(aligned, names):
    count = min(len(aligned[s]) for s in names)
    panel = {s: aligned[s][-count:] for s in names}
    bars = panel[names[0]]
    grid = [(b.session, b.open_time, b.available_time) for b in bars]
    if not count or any([(b.session, b.open_time, b.available_time) for b in series] != grid
                        for series in panel.values()):
        raise ValueError("matched sector timestamps required")
    rows = []
    for i in range(20, count-2):
        decision = bars[i].available_time
        x = relative(panel, names, i)
        raw = [payoff(panel[s][i+1], panel[s][i+2], decision) for s in names]
        rows.append([decision, bars[i+1].session, bars[i+2].available_time, x,
                     [value-raw[0] for value in raw[1:]]])
    return rows


def build():
    spec = study.protocol()
    path = study.ROOT / "configs/universes/stock_research_107_complete.json"
    if checksum(path) != spec["universe_sha256"]:
        raise ValueError("original universe required")
    dates = calendar(read_dataset(study.ROOT / "data/datasets" / spec["dataset"]), spec)
    bars, _ = load(study.ROOT / "data/raw/universe-expansion" / spec["snapshot"])
    aligned = align(bars, spec, read_universe(path))
    if [b.session for b in aligned[spec["benchmark"]][-len(dates):]] != dates:
        raise ValueError("registered SPY dates required")
    result = {}
    for group in ("main", "extended"):
        names = [spec["benchmark"], *spec[group]]
        result[group] = dict(names=names, fields=fields(names), rows=panel_rows(aligned, names))
    return dict(protocol=study.PROTOCOL, panels=result)


def validate(data):
    if digest(data) != study.PAYLOAD or data["protocol"] != study.PROTOCOL:
        raise ValueError("registered sector lead observations required")
    return data


def split(panel, year):
    names, rows = panel["fields"], panel["rows"]
    probe = [r for r in rows if r[1].startswith(str(year)+"-")]
    cutoff = min(timestamp(r[0]) for r in probe)
    train = [r for r in rows if timestamp(r[2]) < cutoff]
    norm = Normalizer.fit(names, [r[3] for r in train])

    def arrays(part):
        x = np.asarray([norm.transform(r[3], names) for r in part])
        y = np.asarray([r[4] for r in part])
        if (y.shape != (len(x), len(panel["names"])-1)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("incomplete sector dates")
        return x, y

    return arrays(train), arrays(probe), [r[:3] for r in probe], asdict(norm)


def folds(data):
    spec = study.protocol()
    panels = validate(data)["panels"]
    for group, years in (("main", spec["years"]), ("extended", [2020])):
        panel = panels[group]
        for year in years:
            fit, probe, ids, norm = split(panel, year)
            for seed in spec["seeds"]:
                draws = samples(len(fit[0]), seed, spec["replicates"], spec["block"], size=1)
                meta = dict(panel=group, year=year, seed=seed, names=panel["names"],
                            training_dates=len(fit[0]), probe_dates=len(ids), normalizer=norm,
                            prior=fit[1].mean(axis=0).tolist(), keys_sha256=digest(ids),
                            samples_sha256=digest(draws.tolist()))
                yield f"{group}-{year}-{seed}", meta, fit, probe, draws


if __name__ == "__main__":
    data = validate(build())
    write_once(study.ROOT / "data/datasets" / study.PAYLOAD / "dataset.json", canonical(data))
    print(study.PAYLOAD, {k: len(p["rows"]) for k, p in data["panels"].items()})
