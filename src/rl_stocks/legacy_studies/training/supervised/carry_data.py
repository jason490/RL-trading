"""First eligible overnight and net open-to-open outcomes on a complete panel."""

from copy import deepcopy
from dataclasses import asdict
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import Normalizer, read_dataset
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.training.supervised.carry_spec import PAYLOAD, PROTOCOL, ROOT, protocol

WINDOWS = (1, 5, 20)
FIELDS = NAMES + tuple(f"{scope}_{part}_{window}" for scope in ("symbol", "panel")
                       for window in WINDOWS for part in ("overnight", "intraday"))


def components(bars, i):
    if not 20 <= i < len(bars):
        raise ValueError("twenty completed returns required")
    gaps, intraday = [], []
    for j in range(i-19, i+1):
        prev, bar = bars[j-1], bars[j]
        if (prev.symbol != bar.symbol or not prev.session < bar.session
                or timestamp(bar.available_time) > timestamp(bars[i].available_time)):
            raise ValueError("ordered causal bars required")
        gaps.append((bar.open + bar.dividend) * bar.split / prev.close - 1)
        intraday.append(bar.close / bar.open - 1)
    return [mean(values[-w:]) for w in WINDOWS for values in (gaps, intraday)]


def outcome(before, entry, exit_bar, atr):
    return outcome_details(before, entry, exit_bar, atr)[0]


def outcome_details(before, entry, exit_bar, atr):
    """Return original targets and the costs of the realized open-liquidation branch."""
    if (before.symbol != entry.symbol or entry.symbol != exit_bar.symbol
            or not before.session < entry.session < exit_bar.session <= "2020-12-02"
            or timestamp(entry.available_time) >= timestamp(exit_bar.open_time)):
        raise ValueError("ordered training-only triplet required")
    total, incremental, expenses = [], [], []
    for side in (-1, 1):
        sim = Simulator()
        row = sim.advance([side, 1., 1., 1.], before, entry, atr)
        immediate = deepcopy(sim)
        immediate.trade(0, entry.close, entry.event_time, "exit_close")
        # A position closed at the session close owes no overnight borrow.
        close_cash = immediate.portfolio.cash + row["borrow_cost"]
        sim.portfolio.corporate_action(exit_bar)
        if exit_bar.split != 1 and sim.protection:
            sim.protection = tuple(v / exit_bar.split for v in sim.protection)
        sim.protect(exit_bar, gap_only=True)
        sim.trade(0, exit_bar.open, exit_bar.open_time, "exit_open")
        total.append(sim.portfolio.cash / sim.config.initial_equity - 1)
        incremental.append((sim.portfolio.cash - close_cash) / sim.config.initial_equity)
        events = sim.portfolio.events
        expenses.append(dict(fees=sum(e["fee"] for e in events), impact=sum(e["impact"] for e in events),
                             borrow=row["borrow_cost"], fills=len(events)))
    return total + incremental, expenses


def build(data):
    spec = protocol()
    if digest(data) != spec["dataset"] or data["names"] != list(NAMES):
        raise ValueError("original daily source required")
    symbols = set(data["manifest"]["evaluation_symbols"])
    panel = {k: e for k, e in sorted(data["episodes"].items())
             if e["split"] == "train" and e["symbol"] in symbols}
    if len(panel) != 26 or {e["symbol"] for e in panel.values()} != symbols:
        raise ValueError("complete original panel required")
    paths = {k: [Bar(**b) for b in e["bars"]] for k, e in panel.items()}
    bars = next(iter(paths.values()))
    dates = [(b.session, b.available_time) for b in bars]
    if (bars[-1].session != spec["through"] or any(
            [(b.session, b.available_time) for b in path] != dates for path in paths.values())):
        raise ValueError("matched training availability required")
    rows = []
    for i in range(20, len(bars)-1):
        if bars[i+1].session < spec["start"]:
            continue
        own = {k: components(path, i) for k, path in paths.items()}
        market = [mean(col) for col in zip(*own.values(), strict=True)]
        for key, path in paths.items():
            x = panel[key]["features"][i] + own[key] + market
            y = release = None
            if i+2 < len(bars):
                y = outcome(*path[i:i+3], panel[key]["atr"][i])
                release = bars[i+2].available_time
            rows.append([key, bars[i].available_time, bars[i+1].available_time, release, x, y])
    return dict(protocol=PROTOCOL, fields=list(FIELDS), rows=rows)


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL or data["fields"] != list(FIELDS):
        raise ValueError("locked carry payload required")
    return data


def split(rows, year, arm):
    spec = protocol()
    if year not in spec["years"] or arm not in spec["arms"]:
        raise ValueError("unregistered carry fold")
    return split_features(rows, year, NAMES if arm == "daily" else FIELDS)


def split_features(rows, year, names):
    """Keep only outcomes released strictly before the first prediction."""
    probe = [r for r in rows if int(r[2][:4]) == year]
    first = min(timestamp(r[1]) for r in probe)
    fit = [r for r in rows if r[3] is not None and timestamp(r[3]) < first]
    norm = Normalizer.fit(names, [r[4][:len(names)] for r in fit])

    def arrays(part):
        x = np.asarray([norm.transform(r[4][:len(names)], names) for r in part])
        y = np.asarray([r[5] for r in part if r[5] is not None])
        if y.shape != (len(y), 4) or not np.isfinite(y).all() or any(r[5] is not None for r in part[len(y):]):
            raise ValueError("only terminal outcomes may be missing")
        return x, y

    return arrays(fit), arrays(probe), [r[:3] for r in probe], asdict(norm)


def samples(count, seed, replicates, block, size=26):
    dates, partial = divmod(count, size)
    if partial or dates < block:
        raise ValueError("complete date blocks required")
    starts = np.random.default_rng(seed).integers(dates, size=(replicates, (dates+block-1)//block))
    ids = (starts[:, :, None] + np.arange(block)).reshape(replicates, -1)[:, :dates] % dates
    return (ids[:, :, None] * size + np.arange(size)).reshape(replicates, count)


def folds(data):
    rows = validate(data)["rows"]
    spec = protocol()
    for year in spec["years"]:
        for arm in spec["arms"]:
            fit, probe, keys, norm = split(rows, year, arm)
            for seed in spec["seeds"]:
                indices = samples(len(fit[0]), seed, spec["replicates"], spec["block"])
                meta = dict(year=year, arm=arm, seed=seed, training_rows=len(fit[0]), probe_rows=len(keys),
                            scored_rows=len(probe[1]), keys_sha256=digest(keys), normalizer=norm,
                            samples_sha256=digest(indices.tolist()), prior=fit[1].mean(axis=0).tolist())
                yield f"{year}-{arm}-{seed}", meta, fit, probe, indices


if __name__ == "__main__":
    root = ROOT / "data/datasets"
    data = validate(build(read_dataset(root / protocol()["dataset"])))
    write_once(root / PAYLOAD / "dataset.json", canonical(data))
    print(PAYLOAD, len(data["rows"]))
