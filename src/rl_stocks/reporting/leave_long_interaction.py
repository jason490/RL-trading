"""Reproduce the five-session leave-long interaction report without refitting."""

import json

from rl_stocks.evaluation.leave_long_interaction_spec import OUTPUT, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.short_permission import GROUPS, PERIODS, _pct, write_symbols

ARMS = ("holding", "always_long", "control", "parent_candidate", "candidate")
LABELS = {
    "holding": "Holding",
    "always_long": "Always long",
    "control": "Seven-feature ridge",
    "parent_candidate": "Leave-long ridge",
    "candidate": "Interaction ridge",
}


def _table(cell, labels=LABELS):
    lines = [
        "| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Switches | Decliners | Positive with short |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for group in GROUPS:
            row = cell[arm]["groups"][group]
            short = "—" if arm == "holding" else f"{row['short']:+.2f} pp"
            lines.append(
                f"| {labels[arm]} | {group} | {_pct(row['net'])} | {_pct(row['holding'])} | "
                f"{row['excess']:+.2f} pp | {row['drawdown']:.2f}% | {row['holding_drawdown']:.2f}% | "
                f"${row['costs']:.0f} | {short} | {row['switches']:.1f} | {row['decliners']} | "
                f"{row['positive_and_short']} |")
    return lines


def _year_table(cell):
    years = list(cell["holding"]["years"])
    lines = [
        "| Year | Holding | Always long | Control | Leave-long | Candidate | Candidate excess | Rising |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for year in years:
        holding = cell["holding"]["years"][year]
        parent = cell["parent_candidate"]["years"][year]
        candidate = cell["candidate"]["years"][year]
        lines.append(
            f"| {year} | {_pct(holding['net'])} | {_pct(cell['always_long']['years'][year]['net'])} | "
            f"{_pct(cell['control']['years'][year]['net'])} | {_pct(parent['net'])} | "
            f"{_pct(candidate['net'])} | {candidate['excess']:+.2f} pp | `{holding['rising']}` |")
    return lines


def readme(result):
    lines = [
        "# Five-session leave-long interaction ridge · December 31, 2026",
        "",
        f"**Seed 11 {'passed' if result['screen']['passed'] else 'failed'} the historical screen.**",
        f"Control reproduction {'passed' if result['screen']['control_reproduced'] else 'failed'}.",
        f"Parent candidate reproduction {'passed' if result['screen']['parent_reproduced'] else 'failed'}.",
        f"Window gates {'passed' if result['screen']['window'] else 'failed'}.",
        f"Rising-year gates {'passed' if result['screen']['rising_years'] else 'failed'}.",
        "The 2021–2023 comparison is exploratory. No promotion or orders.",
        "",
        "[Methods](../../docs/leave-long-advantage.md) · "
        "[Protocol](../../configs/experiments/leave_long_interaction.json) ·",
        "[Parent protocol](../../configs/experiments/leave_long.json) · "
        "[Every ticker and side P&L](symbols.csv) · "
        "[Weights, decisions and rolling returns](evaluation.json)",
        "",
        "The model appends one fold-standardized product of `volatility_20` and `ema_50_ratio`",
        "to the seven daily features under the unchanged `open-hold-v1` contract and alpha-1 penalty.",
        "The annualized target is a positive net return and at least five points above holding",
        "in each group. Residuals subtract the strongest contribution from cumulative excess",
        "on unchanged paths. Rolling windows include partial boundary months.",
        "",
    ]
    groups = result["results"]["training"]["candidate"]["groups"]
    limit = result["inputs"]["parent"]["screen_gates"]["maximum_drawdown_gap_pp"]
    for group in ("stocks", "etfs"):
        row = groups[group]
        gap = row["holding_drawdown"] - row["drawdown"]
        if gap > limit:
            lines += [
                f"Mean maximum drawdown for {group} was {gap:.2f} points worse than holding,"
                f" exceeding the {limit:.2f}-point allowance.",
                "",
            ]
    for period, label in PERIODS.items():
        cells = result["results"][period]
        candidate = cells["candidate"]
        counts = candidate["requests"]
        lines += [
            f"## {label}",
            "",
            f"Profitability and robustness goal {'met' if candidate['profit_goal_met'] else 'missed'}.",
            f"Requests included {counts['long']:,} long, {counts['cash']:,} cash and {counts['short']:,} short.",
            "",
            "| Group | Annual net | Annual holding | Lead (pp) | Ex best day | Ex best month | Ex best year | Winning 12-month windows |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group in ("stocks", "etfs"):
            stats = candidate["robustness"][group]
            windows = stats["rolling_12_months"]
            wins = sum(w["excess"] > 0 for w in windows)
            residuals = " | ".join(
                f"{v['residual']:+.2f} ({v['best']})"
                for v in (stats["concentration"][k] for k in ("day", "month", "year"))
            )
            lines.append(
                f"| {group} | {stats['annual_net']:.2f}% | {stats['annual_holding']:.2f}% | "
                f"{stats['annual_excess']:+.2f} | {residuals} | {wins}/{len(windows)} |"
            )
        median = candidate["groups"]["stocks"]["median_stock_excess"]
        lines += ["", f"Median stock excess was {median:+.2f} points. Each account started with $100,000.", ""]
        lines += _table(cells) + [""] + _year_table(cells) + [""]
    for trial in result["confirmations"]:
        lines.append(f"Deterministic repeat {trial['seed']} passed the screen = {trial['screen']['passed']}.")
    if result["zero_fee"]:
        lines += [
            "",
            "## Zero-fee replay (reporting only)",
            "",
            "Replays frozen candidate weights with `fee_bps = 0.0` and `impact_bps = 2.0` after passing the screen.",
            "",
            "| Window | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Switches |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for period, label in PERIODS.items():
            for group in GROUPS:
                row = result["zero_fee"][period]["groups"][group]
                lines.append(
                    f"| {label} | {group} | {_pct(row['net'])} | {_pct(row['holding'])} | "
                    f"{row['excess']:+.2f} pp | {row['drawdown']:.2f}% | {row['holding_drawdown']:.2f}% | "
                    f"${row['costs']:.0f} | {row['switches']:.1f} |"
                )
    else:
        lines.append("Zero-fee replay stayed inactive.")
    return "\n".join(lines) + "\n"


def publish(output=OUTPUT):
    path = output / "evaluation.json"
    result = json.loads(path.read_bytes())
    receipt = json.loads((output / "completion.json").read_bytes())
    if (receipt["files"]["evaluation.json"] != checksum(path)
            or result["protocol"] != PROTOCOL
            or result["inputs"] != protocol()
            or result["development_used_for_selection"]
            or result["retired_test_access"]
            or result["performance_promotion"]):
        raise ValueError("verified historical leave-long-interaction results required")
    write_symbols(result, output / "symbols.csv", lineterminator="\n")
    (output / "README.md").write_text(readme(result))


if __name__ == "__main__":
    publish()
