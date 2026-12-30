"""Verified, reporting-only comparisons on all matched ridge account paths."""

from collections import Counter
import json
from math import fsum, isclose
from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.data.universe.config import read_universe
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation import directional_transfer as transfer
from rl_stocks.evaluation import june_excess as june
from rl_stocks.evaluation import stock_transfer
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import horizon
from rl_stocks.training.supervised.carry_spec import PAYLOAD, ROOT

PROTOCOL = "2762b1820bd68746baca451627d4ba4a7544fcf0fcaab9dccb1c8eb29c6e3a5d"
OUTPUT = ROOT / "results/sector-diagnostics-2026-12-29"
PANEL = ROOT / "configs/universes/stock_research_107_complete.json"
RECIPE = ROOT / "configs/shadow/forward_validation.json"
INITIAL = SimulationConfig().initial_equity


def protocol():
    path = ROOT / "configs/experiments/sector_diagnostics.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed sector diagnostics required")
    spec = json.loads(path.read_bytes())
    for source, field in ((PANEL, "universe"), (RECIPE, "recipe"), (transfer.OUTPUT, "source")):
        if checksum(source) != spec[field + "_sha256"]:
            raise ValueError("changed sector diagnostics source")
    return spec


def scenarios(spec):
    """Use existing forecasts, simulator and verified complete paths for all five variants."""
    prior = stock_transfer.STUDY / "transfer.json"
    if checksum(prior) != transfer.PRIOR:
        raise ValueError("changed transfer reference")
    previous = json.loads(prior.read_bytes())
    refs = json.loads(transfer.OUTPUT.read_bytes())
    if any(source[k] != spec[k] for source in (previous, refs) for k in ("dataset", "period")):
        raise ValueError("matched dates and sources required")
    for name, original, extra, table, identity, _ in transfer.scenarios():
        ref = refs["cells"][name]
        if identity != ref["original_paths_sha256"]:
            raise ValueError("original paths changed")
        yield name, original, extra, table, identity, ref
    # The earlier one-session payoff control is the fifth matched model.
    root = ROOT / "data/datasets"
    original, extra = stock_transfer.panels(read_dataset(root / spec["dataset"]))
    calendar = next(iter(original.values()))["bars"]
    market = stock_transfer.context(read_dataset(root / PAYLOAD)["rows"], original)
    windows, rows = stock_transfer.transfer_rows(extra, calendar, market)
    report, tables = stock_transfer.forecasts("one", read_dataset(root / horizon.PAYLOAD), original, rows)
    for seed in spec["seeds"]:
        name = f"one-{seed}"
        yield name, original, windows, tables.pop(seed), report["cells"][name]["paths_sha256"], previous["cells"][name]


def execution(run):
    """Count signed requests and realized inventory separately. No hypothetical fills."""
    rows = run["rows"]
    requested = [r["raw_action"][0] for r in rows]
    if not rows or not set(requested) <= {-1, 0, 1}:
        raise ValueError("nonempty discrete requests required")
    positions = [int(r["quantity"] > 0) - int(r["quantity"] < 0) for r in rows]
    rejected = Counter(r["rejected"] for r in rows if r["rejected"])
    events = run["events"]
    fills = Counter(e["reason"] for e in events)
    fees = fsum(e["impact"] + e["fee"] for e in events)
    borrow = fsum(r["borrow_cost"] for r in rows)
    if not isclose(fees + borrow, run["metrics"]["costs"], abs_tol=1e-5, rel_tol=0):
        raise ValueError("fill costs do not reconcile")
    return dict(sessions=len(rows), short_requests=requested.count(-1), flat_requests=requested.count(0),
                short_closes=positions.count(-1), flat_closes=positions.count(0),
                request_changes=sum(a != b for a, b in zip(requested, requested[1:])),
                different_at_close=sum(a != b for a, b in zip(requested, positions, strict=True)),
                short_request_long_close=sum(a == -1 and b == 1 for a, b in zip(requested, positions, strict=True)),
                rejected=sum(rejected.values()), gap_rejections=rejected["gap_invalid_geometry"],
                protection_first=rejected["protective_fill_precedes_signal"],
                stops=fills["stop"], near=fills["target_near"], far=fills["target_far"],
                reversals=fills["reverse_close"], holding_limit=fills["holding_limit"],
                fill_cost=fees, borrow=borrow)


def returns(run, dates):
    policy, hold = run["rows"], run["baselines"]["buy_hold"]["rows"]
    if (not dates or sorted(set(dates)) != dates or dates[-1] > "2020-12-02"
            or any([r["session"] for r in rows] != dates for rows in (policy, hold))):
        raise ValueError("aligned training calendar required")
    equity = np.array([[r["equity"], b["equity"]] for r, b in zip(policy, hold, strict=True)])
    if not np.isfinite(equity).all() or np.any(equity <= 0):
        raise ValueError("positive finite paths required")
    differences = np.diff(equity, axis=0, prepend=[[INITIAL, INITIAL]]) * 100 / INITIAL
    excess = differences[:, 0] - differences[:, 1]
    by_year = {}
    for year in sorted({d[:4] for d in dates}):
        i = next(i for i, d in enumerate(dates) if d.startswith(year))
        j = max(i for i, d in enumerate(dates) if d.startswith(year))
        by_year[year] = (100 * (equity[j] / (equity[i-1] if i else INITIAL) - 1)).tolist()
    m, b = run["metrics"], run["baselines"]["buy_hold"]["metrics"]
    net, held = 100 * m["net_return"], 100 * b["net_return"]
    np.testing.assert_allclose(differences.sum(axis=0), [net, held], atol=1e-8, rtol=0.)
    side = run["directional"]
    short = 100 * side["short_return_contribution"]
    np.testing.assert_allclose(net, short + 100 * side["long_return_contribution"], atol=1e-8, rtol=0.)
    stats = dict(net=net, holding=held, excess=net-held, drawdown=100*m["max_drawdown"],
                 holding_drawdown=100*b["max_drawdown"], short=short, costs=m["costs"],
                 turnover=m["turnover"], annual=by_year, execution=execution(run))
    return stats, excess


def replay(folder):
    spec = protocol()
    sectors = {row["symbol"]: row["sector"] for row in read_universe(PANEL)["instruments"]
               if row["role"] == "tradable"}
    dates = None
    sources = {}
    for name, original, extra, table, identity, ref in scenarios(spec):
        if name in sources:
            raise ValueError("duplicate scenario")
        sources[name] = [identity, ref["paths_sha256"]]
        sides = requests({**original, **extra}, table)
        stats, daily = {}, {}
        for group, panel, paths, held in (("original", original, identity, HOLDING),
                                          ("transfer", extra, ref["paths_sha256"], ref["holding_sha256"])):
            runs = june.replay(panel, sides, paths, held)
            for run in runs.values():
                symbol = run["symbol"]
                if dates is None:
                    dates = [r["session"] for r in run["rows"]]
                    if [dates[0], dates[-1]] != spec["period"]:
                        raise ValueError("changed period")
                row, daily[symbol] = returns(run, dates)
                category = "etfs" if symbol in UNIVERSE else group
                stats[symbol] = dict(row, panel=category, sector=sectors[symbol])
            del runs
        if set(stats) != set(sectors) or len(stats) != 111:
            raise ValueError("complete 111-instrument paths required")
        symbols = sorted(stats)
        # Only local per-session contributions are temporary. The public summary
        # keeps the path digests, seed statistics and all aggregate sensitivities.
        np.save(folder / (name+".npy"), np.stack([daily[s] for s in symbols]), allow_pickle=False)
        write_once(folder / (name+".json"), json.dumps(stats, sort_keys=True, allow_nan=False).encode())
        print(name, "verified", flush=True)
    if set(sources) != {f"{arm}-{seed}" for arm in spec["arms"] for seed in spec["seeds"]}:
        raise ValueError("all five policies and all seeds required")
    files = {name+ext: checksum(folder/(name+ext)) for name in sources for ext in (".npy", ".json")}
    write_once(folder/"paths.json", json.dumps(dict(protocol=PROTOCOL, sources=sources, dates=dates,
                                                   checksums=files, evaluation_sha256=checksum(__file__)),
                                              sort_keys=True).encode())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    args = parser.parse_args()
    args.staging.mkdir(parents=True, exist_ok=False)
    replay(args.staging)
