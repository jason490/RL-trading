"""Reconcile realized peak-to-trough losses on the frozen training-window paths."""

from collections import Counter
import json
import math
from statistics import mean

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation import directional_transfer as source
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction import directional_attribution
from rl_stocks.evaluation.direction_classifiers import HOLDING, account
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.pnl_bridge import bridge, holding_bridge
from rl_stocks.training.supervised.carry_spec import ROOT

SOURCE = "d979068385258d83303253e4dd571ac8e1e060fcd5bb6a920da526fb7e634fd9"
OUTPUT = ROOT / "results/drawdown-windows-2026-12-27/diagnostic.json"


def worst(equity):
    """Return the first worst trough and its most recent high, including initial capital."""
    if len(equity) < 2 or any(not math.isfinite(v) or v <= 0 for v in equity):
        raise ValueError("finite positive equity history required")
    high = start = end = 0
    loss = 0.
    for i, value in enumerate(equity):
        if value >= equity[high]:
            high = i
        change = value / equity[high] - 1
        if change < loss:
            start, end, loss = high, i, change
    return start, end, loss


def check(actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-8, rel_tol=0):
        raise ValueError("unreconciled drawdown")


def components(rows, start, end, capital):
    parts = [r["components"] for r in rows[start:end]]

    def total(*names):
        return math.fsum(p[k] for p in parts for k in names)*100/capital

    return dict(overnight=total("overnight"), day=total("inherited_intraday", "fill_to_close"),
                dividends=total("dividends"), costs=total("fees", "impact", "borrow"))


def split_sides(episode, run, start, end, capital):
    """Subtract two marked P&L snapshots so inherited positions keep the correct basis."""
    def snapshot(n):
        if n == 0:
            return 0., 0.
        rows = run["rows"][:n]
        events = [e for e in run["events"] if e["time"][:10] <= rows[-1]["session"]]
        positions = directional_attribution(episode, rows, events)
        return positions["long_net_pnl"], positions["short_net_pnl"]

    return {side: (b-a)*100/capital for side, a, b in
            zip(("long", "short"), snapshot(start), snapshot(end), strict=True)}


def attribute(episode, run):
    cfg = SimulationConfig()
    initial = cfg.initial_equity
    holding = run["baselines"]["buy_hold"]
    policy = bridge(episode, run["rows"], run["events"], initial, training=True)
    passive = holding_bridge(episode, holding, cfg, training=True)
    dates = [bar["session"] for bar in episode["bars"]]
    x = [initial]+[r["equity"] for r in run["rows"]]
    h = [initial]+[r["equity"] for r in holding["rows"]]
    start, end, loss = worst(x)
    _, _, passive_loss = worst(h)
    check(loss, run["metrics"]["max_drawdown"])
    check(passive_loss, holding["metrics"]["max_drawdown"])
    held = 100*(h[end]/h[start]-1)
    sides = split_sides(episode, run, start, end, x[start])
    model = components(policy["rows"], start, end, x[start])
    base = components(passive["rows"], start, end, h[start])
    check(sum(sides.values()), loss*100)
    check(sum(model.values()), loss*100)
    check(sum(base.values()), held)
    cutoff = dates.index("2019-12-31")
    before = (x[cutoff]-h[cutoff])*100/initial
    after = ((x[-1]-x[cutoff])-(h[-1]-h[cutoff]))*100/initial
    check(before+after, policy["net_return_pp"]-passive["net_return_pp"])
    return dict(peak=dates[start], trough=dates[end], sessions=end-start,
                drawdown=100*loss, holding_drawdown=100*passive_loss, holding_interval=held,
                pre2020_excess=before, in2020_excess=after, **sides, **model,
                **{"holding_"+k: v for k, v in base.items()})


def summarize(records):
    if not records:
        raise ValueError("empty panel")
    values = {k: mean(r[k] for r in records) for k in records[0] if k not in ("peak", "trough")}
    months = Counter(r["trough"][:7] if r["sessions"] else "none" for r in records)
    return dict(accounts=len(records), trough_months=dict(months), **values)


def common_month(groups):
    """A strict majority in both stock panels must share the same trough month."""
    def majorities(group):
        return {m for m, n in group["trough_months"].items() if m != "none" and 2*n > group["accounts"]}

    return sorted(majorities(groups["stocks"]) & majorities(groups["transfer"]))


def replay(panel, sides, paths, held):
    runs = {k: account(k, e, sides) for k, e in panel.items()}
    if digest(runs) != paths or digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()}) != held:
        raise ValueError("published account and holding hashes required")
    return {e["symbol"]: attribute(e, runs[k]) for k, e in panel.items()}


def audit():
    if checksum(source.OUTPUT) != SOURCE:
        raise ValueError("verified transfer evidence required")
    report = json.loads(source.OUTPUT.read_bytes())
    cells, pooled, dates = {}, {}, {}
    for key, original, windows, table, identity, _ in source.scenarios():
        ref = report["cells"][key]
        if identity != ref["original_paths_sha256"] or key in cells:
            raise ValueError("changed original accounts")
        sides = requests({**original, **windows}, table)
        panel = replay(original, sides, identity, HOLDING)
        extra = replay(windows, sides, ref["paths_sha256"], ref["holding_sha256"])
        groups = {"stocks": [r for s, r in panel.items() if s not in UNIVERSE],
                  "etfs": [r for s, r in panel.items() if s in UNIVERSE], "transfer": list(extra.values())}
        dates[key] = {s: [r["peak"], r["trough"]] for s, r in {**panel, **extra}.items()}
        cells[key] = {name: summarize(rows) for name, rows in groups.items()}
        pooled.setdefault(key.rsplit("-", 1)[0], {name: [] for name in groups})
        for name, rows in groups.items():
            pooled[key.rsplit("-", 1)[0]][name].extend(rows)
        check(cells[key]["transfer"]["drawdown"], ref["transfer"]["drawdown"]*100)
        print(key, "reconciled", flush=True)
    if set(cells) != set(report["cells"]) or len(cells) != 12:
        raise ValueError("all 12 paired paths required")
    means = {key: {g: summarize(r) for g, r in groups.items()} for key, groups in pooled.items()}
    return dict(cells=cells, means=means, windows=dates, source_sha256=SOURCE, dataset=report["dataset"],
                period=report["period"], shared_month=common_month(means["directional-separated"]),
                training_performed=False, retired_test_access=False, development_evaluated=False,
                performance_promotion=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
