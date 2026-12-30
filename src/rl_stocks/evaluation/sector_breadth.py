"""Seed-paired breadth and leave-one-out diagnostics. No outcome drives an action."""

import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.core.files import write_once
from rl_stocks.data.universe.config import SECTORS, read_universe
from rl_stocks.evaluation import sector_diagnostics
from rl_stocks.evaluation.sector_diagnostics import OUTPUT, PANEL, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum

SCALARS = ("net", "holding", "excess", "drawdown", "holding_drawdown", "short", "costs", "turnover")
YEARS = ("2018", "2019", "2020")
PANELS = ("original", "transfer", "etfs")


def omitted(values, categories):
    """Remove an entire group from the mean, reweighting every remaining asset equally."""
    if set(values) != set(categories) or not values or len(set(categories.values())) < 2:
        raise ValueError("two or more distinct groups required")
    return {key: mean(v for s, v in values.items() if categories[s] != key)
            for key in sorted(set(categories.values()))}


def sensitivity(dates, increments):
    x = np.asarray(increments)
    if (len(dates) != len(x) or sorted(set(dates)) != dates or not np.isfinite(x).all()
            or x.ndim != 1 or "2020-06-11" not in dates):
        raise ValueError("matching chronological daily excess required")
    months = {}
    for d, gain in zip(dates, x.tolist(), strict=True):
        months[d[:7]] = months.get(d[:7], 0.) + gain
    peak = max(months, key=months.get)
    total = float(x.sum())
    return dict(strongest_day=dates[int(x.argmax())], without_best_day=total-float(x.max()),
                strongest_month=peak, without_best_month=total-months[peak],
                without_june_11=total-float(x[dates.index("2020-06-11")]),
                without_june=total-months["2020-06"],
                before_2020=sum(g for m, g in months.items() if m < "2020"))


def average(rows):
    output = {field: mean(r[field] for r in rows) for field in SCALARS}
    years = tuple(sorted(rows[0]["annual"]))
    if years not in (YEARS, YEARS[1:]) or any(tuple(sorted(r["annual"])) != years for r in rows):
        raise ValueError("matching full or shorter execution years required")
    output["annual"] = {y: np.mean([r["annual"][y] for r in rows], axis=0).tolist() for y in years}
    output["execution"] = {k: mean(r["execution"][k] for r in rows) for k in rows[0]["execution"]}
    return output


def summarize(batch, changes, dates):
    """Average per symbol first. No pooling original and transfer panels for decisions."""
    by_symbol = {}
    for symbol, runs in batch.items():
        if len(runs) != 3 or len({r["holding"] for r in runs}) != 1:
            raise ValueError("three seeds on identical holding required")
        avg = average(runs)
        by_symbol[symbol] = dict(avg, seeds_ahead=sum(r["excess"] > 0 for r in runs),
                                 seed_net=[r["net"] for r in runs])
    result = average(list(by_symbol.values()))
    excess = {k: row["excess"] for k, row in by_symbol.items()}
    annual = {y: (v[0] - v[1]) for y, v in result["annual"].items()}
    gain = np.mean([changes[s] for s in by_symbol], axis=0)
    np.testing.assert_allclose(gain.sum(), result["excess"], atol=1e-8, rtol=0.)
    result.update(sensitivity(dates, gain))
    decliners = [r for r in by_symbol.values() if r["holding"] < 0]
    result.update(n=len(batch), median_excess=median(excess.values()),
                  ahead=sum(e > 0 for e in excess.values()),
                  ahead_all=sum(v["seeds_ahead"] == 3 for v in by_symbol.values()),
                  profitable=sum(v["net"] > 0 for v in by_symbol.values()),
                  annual_excess=annual, years_ahead=sum(x > 0 for x in annual.values()),
                  decliners=len(decliners), positive_and_short=sum(
                      v["net"] > 0 and v["short"] > 0 for v in decliners),
                  seed_net=[mean(r[i]["net"] for r in batch.values()) for i in range(3)],
                  seed_drawdown=[mean(r[i]["drawdown"] for r in batch.values()) for i in range(3)])
    if len(batch) > 1:
        result["without_one"] = omitted(excess, {s: s for s in batch})
    return result


def load_staging(folder, spec):
    manifest = json.loads((folder/"paths.json").read_bytes())
    dates = manifest["dates"]
    if (manifest["protocol"] != PROTOCOL or [dates[0], dates[-1]] != spec["period"]
            or len(dates) != 736 or set(manifest["sources"]) != {
                f"{a}-{s}" for a in spec["arms"] for s in spec["seeds"]}):
        raise ValueError("incomplete path receipt")
    if (manifest["evaluation_sha256"] != checksum(sector_diagnostics.__file__)
            or manifest["checksums"] != {name+ext: checksum(folder/(name+ext))
                                         for name in manifest["sources"] for ext in (".json", ".npy")}):
        raise ValueError("changed accounting paths or evaluator")
    sectors = {v["symbol"]: v["sector"] for v in read_universe(PANEL)["instruments"]
               if v["role"] == "tradable"}
    paths = {}
    identity = {}
    for name in manifest["sources"]:
        rows = json.loads((folder/(name+".json")).read_bytes())
        if sorted(sectors) != list(rows):
            raise ValueError("complete symbol order required")
        daily = np.load(folder/(name+".npy"), allow_pickle=False)
        if daily.shape != (len(rows), len(dates)) or not np.isfinite(daily).all():
            raise ValueError("finite asset by date contributions required")
        for i, (s, r) in enumerate(rows.items()):
            key = (r["panel"], r["sector"], r["holding"], r["holding_drawdown"])
            if (r["sector"] != sectors[s] or identity.setdefault(s, key) != key
                    or (s in UNIVERSE) != (r["panel"] == "etfs")):
                raise ValueError("unmatched groups or baselines")
            np.testing.assert_allclose([r["net"] - r["holding"], daily[i].sum()],
                                       r["excess"], atol=1e-8, rtol=0.)
        paths[name] = (rows, daily)
    if [sum(x[0] == p for x in identity.values()) for p in PANELS] != [22, 85, 4]:
        raise ValueError("original, transfer and ETF panel sizes changed")
    return manifest, paths, identity


def audit(folder):
    spec = protocol()
    manifest, paths, identity = load_staging(folder, spec)
    dates = manifest["dates"]
    panels = {p: sorted(k for k, v in identity.items() if v[0] == p) for p in PANELS}
    groups = dict(panels, original_with_etfs=panels["original"]+panels["etfs"])
    for group in ("original", "transfer"):
        for sector in SECTORS:
            groups[group+"/"+sector] = [s for s in panels[group] if identity[s][1] == sector]
    groups.update({s: [s] for s in identity})
    report = {}
    for arm in spec["arms"]:
        seed_data = [paths[f"{arm}-{s}"] for s in spec["seeds"]]
        batch = {s: [rows[s] for rows, _ in seed_data] for s in identity}
        changes = dict(zip(sorted(batch), np.mean([d for _, d in seed_data], axis=0), strict=True))
        for name, stocks in groups.items():
            row = summarize({s: batch[s] for s in stocks}, changes, dates)
            if name in ("original", "transfer"):
                row["without_sector"] = omitted(
                    {s: mean(r["excess"] for r in batch[s]) for s in stocks},
                    {s: identity[s][1] for s in stocks})
            report.setdefault(name, {})[arm] = row
    return dict(protocol=PROTOCOL, dataset=spec["dataset"], dates=spec["period"], seeds=spec["seeds"],
                sources=manifest["sources"], measured_in="cumulative percent or percentage points",
                labels_as_of=read_universe(PANEL)["selected_on"], arms=spec["arms"],
                summary=report, membership=groups, training_performed=False,
                path_evaluator_sha256=manifest["evaluation_sha256"],
                evaluation_sha256=checksum(__file__), retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT/"breadth.json")
    args = parser.parse_args()
    value = audit(args.staging)
    write_once(args.output, (json.dumps(value, sort_keys=True, allow_nan=False)+"\n").encode())
    print(len(value["sources"]), "cells,", len(value["summary"]), "comparisons")
