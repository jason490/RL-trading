"""Reporting-only concentration of the paired carry comparison on frozen paths."""

import json

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.pnl_bridge import bridge
from rl_stocks.training.supervised.carry_spec import PAYLOAD, PROTOCOL, ROOT, protocol

STUDY = ROOT / "results/eligible-carry-2026-12-25"
EVALUATION = "7b7b63f7ef1cdafaee90b91acde04091359ed70ef33ebbc66d45b16b98ffb765"


def concentration(panel, symbols, dates):
    """Measure dependence on tails. Keep fixed capital and all later fills for date sums."""
    panel = np.asarray(panel, dtype=float)
    if (panel.shape != (len(symbols), len(dates)) or len(symbols) < 3 or len(dates) < 6
            or len(set(symbols)) != len(symbols) or sorted(set(dates)) != list(dates)
            or not np.isfinite(panel).all()):
        raise ValueError("finite aligned panel required")
    days = panel.mean(axis=0)
    accounts = panel.sum(axis=1)
    order = np.argsort(-days, kind="stable")
    months = {}
    for date, value in zip(dates, days, strict=True):
        months[date[:7]] = months.get(date[:7], 0.) + float(value)
    by_symbol = dict(zip(symbols, accounts.tolist(), strict=True))
    strongest = max(months, key=months.get)
    weakest = min(months, key=months.get)
    return dict(total_pp=float(days.sum()), positive_symbols=int((accounts > 0).sum()),
                positive_dates=int((days > 0).sum()), positive_months=sum(v > 0 for v in months.values()),
                best_date=dates[order[0]], best_date_pp=float(days.max()),
                worst_date=dates[order[-1]], worst_date_pp=float(days.min()),
                best_month=strongest, best_month_pp=months[strongest],
                worst_month=weakest, worst_month_pp=months[weakest],
                excluding_best_date_pp=float(days.sum() - days.max()),
                excluding_best_five_dates_pp=float(days[order[5:]].sum()),
                excluding_largest_five_absolute_dates_pp=float(
                    days[np.argsort(-np.abs(days), kind="stable")[5:]].sum()),
                excluding_best_month_pp=float(days.sum() - months[strongest]),
                excluding_best_symbol_pp=float(np.sort(accounts)[:-1].mean()),
                excluding_best_two_symbols_pp=float(np.sort(accounts)[:-2].mean()),
                symbols_pp=by_symbol, months_pp=months)


def contributions(left, right, intraday, net):
    """Partition accounting differences by the two requests, including matched requests."""
    arrays = [np.asarray(a) for a in (left, right, intraday, net)]
    if (len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 3
            or any(not np.isin(a, [-1, 0, 1]).all() for a in arrays[:2])):
        raise ValueError("aligned daily and separated requests required")
    n = arrays[0].shape[0] * arrays[0].shape[1]
    out = {}
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            mask = (arrays[0] == a) & (arrays[1] == b)
            out[f"{a}/{b}"] = dict(count=int(mask.sum()), intraday_pp=float(arrays[2][mask].sum()/n),
                                   net_pp=float(arrays[3][mask].sum()/n))
    return out


def peak_session(daily, separated, dates):
    """Describe the largest positive paired net contribution without altering either path."""
    difference = separated[:, 2] - daily[:, 2]
    if difference.shape[-1] != len(dates) or daily.shape != separated.shape:
        raise ValueError("aligned session histories required")
    i = int(difference.mean(axis=(0, 1)).argmax())
    result = dict(session=dates[i], better_accounts=int((difference[:, :, i] > 0).sum()),
                  account_count=int(difference[:, :, i].size))
    for name, data in (("daily", daily), ("separated", separated)):
        def counts(column):
            return {str(side): int((data[:, column, :, i] == side).sum()) for side in (-1, 0, 1)}

        result[name] = dict(requests=counts(0), inherited=counts(4), closing=counts(5),
                            intraday_pp=float(data[:, 1, :, i].mean()),
                            net_pp=float(data[:, 2, :, i].mean()),
                            overnight_pp=float(data[:, 3, :, i].mean()))
    return result


def replay(episodes, dates, keys, report, group):
    """Check archived decisions against their identity, original equity and holding paths."""
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/carry"
    table = {}
    for year, ids in keys.items():
        path = folder / f"{year}-{group}.json"
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("accepted carry model changed")
        record = json.loads(path.read_bytes())
        if digest(ids) != record["metadata"]["keys_sha256"]:
            raise ValueError("forecast order changed")
        for identity, row in zip(ids, record["decisions"], strict=True):
            table[tuple(identity)] = row
    sides = requests(episodes, table)
    runs = {k: account(k, e, sides) for k, e in episodes.items()}
    reference = report["cells"][group]
    if (len(sides) != 19136 or digest(runs) != reference["paths_sha256"]
            or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != HOLDING):
        raise ValueError("frozen carry account or holding paths changed")
    values = []
    capital = SimulationConfig().initial_equity
    for k, e in episodes.items():
        bars = e["bars"]
        if [b["session"] for b in bars[1:]] != dates:
            raise ValueError("misaligned execution dates")
        rows = bridge(e, runs[k]["rows"], runs[k]["events"], capital, training=True)["rows"]
        values.append([
            [sides[k, a["available_time"], b["available_time"]],
             (r["components"]["inherited_intraday"] + r["components"]["fill_to_close"]) * 100 / capital,
             r["equity_change"] * 100 / capital, r["components"]["overnight"] * 100 / capital,
             {"short": -1, "flat": 0, "long": 1}[r["inherited_side"]], np.sign(position["quantity"])]
            for a, b, r, position in zip(bars[:-1], bars[1:], rows, runs[k]["rows"], strict=True)
        ])
    return np.asarray(values).transpose(2, 0, 1)


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("original carry report required")
    report = json.loads(source.read_bytes())
    spec = protocol()
    if report["protocol_sha256"] != PROTOCOL or report["payload"] != PAYLOAD or report["dataset"] != spec["dataset"]:
        raise ValueError("original carry inputs required")
    root = ROOT / "data/datasets"
    rows = read_dataset(root / PAYLOAD)["rows"]
    keys = {str(y): [r[:3] for r in rows if r[2][:4] == str(y)] for y in spec["years"]}
    view = training_window(read_dataset(root / spec["dataset"]), original_panel_only=True)
    episodes = dict(sorted(view["episodes"].items()))
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    symbols = [e["symbol"] for e in episodes.values()]
    result = dict(dataset=report["dataset"], evaluation_sha256=EVALUATION, holding_sha256=HOLDING,
                  comparison="separated minus daily in points of starting capital",
                  sessions=len(dates), symbols=len(symbols), seeds=spec["seeds"],
                  training_performed=False, development_evaluated=False, retired_test_access=False)
    daily, separated = [np.stack([replay(episodes, dates, keys, report, f"{arm}-{s}")
                                  for s in spec["seeds"]]) for arm in ("daily", "separated")]
    diff = separated - daily
    result["peak"] = peak_session(daily, separated, dates)
    result["requests_daily_separated"] = contributions(daily[:, 0], separated[:, 0], diff[:, 1], diff[:, 2])
    for i, field in enumerate(("intraday", "net"), 1):
        paired = diff[:, i]
        expected = [report["cells"][f"separated-{s}"]["attribution"][field]
                    - report["cells"][f"daily-{s}"]["attribution"][field] for s in spec["seeds"]]
        np.testing.assert_allclose(paired.sum(axis=2).mean(axis=1), expected, atol=1e-8, rtol=0)
        groups = {}
        for label, etf in (("all", None), ("stock", False), ("etf", True)):
            idx = [j for j, sym in enumerate(symbols) if etf is None or (sym in UNIVERSE) == etf]
            names = [symbols[j] for j in idx]
            panels = dict(zip(map(str, spec["seeds"]), paired[:, idx], strict=True))
            panels["mean"] = paired[:, idx].mean(axis=0)
            groups[label] = {k: concentration(v, names, dates) for k, v in panels.items()}
        result[field] = groups
    return result


if __name__ == "__main__":
    result = audit()
    write_once(STUDY / "concentration.json",
               (json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n").encode())
    for name in ("intraday", "net"):
        print(name, result[name]["all"]["mean"]["total_pp"])
