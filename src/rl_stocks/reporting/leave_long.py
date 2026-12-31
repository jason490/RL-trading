"""Reproduce the leave-long report without refitting."""
import json

from rl_stocks.evaluation.leave_long_spec import OUTPUT, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.short_permission import LABELS, PERIODS, _table, _year_table, write_symbols


def readme(result):
    lines = [
        "# Five-session leave-long ridge · December 31, 2026", "",
        f"**Seed 11 {'passed' if result['screen']['passed'] else 'failed'} the historical screen.**",
        f"Control reproduction {'passed' if result['screen']['control_reproduced'] else 'failed'}.",
        f"Window gates {'passed' if result['screen']['window'] else 'failed'}.",
        f"Rising-year gates {'passed' if result['screen']['rising_years'] else 'failed'}.",
        "The 2021–2023 comparison is exploratory. No promotion or orders.", "",
        "[Methods](../../docs/leave-long-advantage.md) · [Protocol](../../configs/experiments/leave_long.json) ·",
        "[Every ticker and side P&L](symbols.csv) · [Weights, decisions and rolling returns](evaluation.json)", "",
        "The annualized target is a positive net return and at least five points above holding",
        "in each group. Residuals subtract the strongest contribution from cumulative excess",
        "on unchanged paths. Rolling windows include partial boundary months.", ""]
    groups = result["results"]["training"]["candidate"]["groups"]
    for group in ("stocks", "etfs"):
        row = groups[group]
        gap = row["holding_drawdown"] - row["drawdown"]
        limit = result["inputs"]["screen_gates"]["maximum_drawdown_gap_pp"]
        if gap > limit:
            lines += [f"Mean maximum drawdown for {group} was {gap:.2f} points worse than holding,"
                      f" exceeding the {limit:.2f}-point allowance.", ""]
    for period, label in PERIODS.items():
        cells = result["results"][period]
        candidate = cells["candidate"]
        counts = candidate["requests"]
        lines += [f"## {label}", "",
                  f"Profitability and robustness goal {'met' if candidate['profit_goal_met'] else 'missed'}.",
                  f"Requests included {counts['long']:,} long, {counts['cash']:,} cash and {counts['short']:,} short.", "",
                  "| Group | Annual net | Annual holding | Lead (pp) | Ex best day | Ex best month | Ex best year | Winning 12-month windows |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for group in ("stocks", "etfs"):
            stats = candidate["robustness"][group]
            windows = stats["rolling_12_months"]
            wins = sum(w["excess"] > 0 for w in windows)
            residuals = " | ".join(f"{v['residual']:+.2f} ({v['best']})"
                                   for v in (stats["concentration"][k] for k in ("day", "month", "year")))
            lines.append(f"| {group} | {stats['annual_net']:.2f}% | {stats['annual_holding']:.2f}% | "
                         f"{stats['annual_excess']:+.2f} | {residuals} | {wins}/{len(windows)} |")
        median = candidate["groups"]["stocks"]["median_stock_excess"]
        lines += ["", f"Median stock excess was {median:+.2f} points. Each account started with $100,000.", ""]
        lines += _table(cells, dict(LABELS, candidate="Leave-long ridge")) + [""] + _year_table(cells) + [""]
    for trial in result["confirmations"]:
        lines.append(f"Deterministic repeat {trial['seed']} passed the screen = {trial['screen']['passed']}.")
    lines.append("Zero-fee replay included." if result["zero_fee"] else "Zero-fee replay stayed closed.")
    return "\n".join(lines) + "\n"


def publish():
    path = OUTPUT / "evaluation.json"
    result = json.loads(path.read_bytes())
    receipt = json.loads((OUTPUT / "completion.json").read_bytes())
    if (receipt["files"]["evaluation.json"] != checksum(path) or result["protocol"] != PROTOCOL
            or result["inputs"] != protocol() or result["development_used_for_selection"]
            or result["retired_test_access"] or result["performance_promotion"]):
        raise ValueError("verified historical leave-long results required")
    write_symbols(result, OUTPUT / "symbols.csv", lineterminator="\n")
    (OUTPUT / "README.md").write_text(readme(result))


if __name__ == "__main__":
    publish()
