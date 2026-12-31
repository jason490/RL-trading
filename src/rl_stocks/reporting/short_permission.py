"""Public tables for the short-permission screen."""

from pathlib import Path
import csv
import json

from rl_stocks.evaluation.short_permission_spec import OUTPUT, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum

LABELS = {
    "holding": "Holding",
    "always_long": "Always long",
    "control": "Seven-feature ridge",
    "candidate": "Short-permission ridge",
}
PERIODS = {
    "training": "2018–2020",
    "development": "2021–2023",
}
ARMS = ("holding", "always_long", "control", "candidate")
GROUPS = ("stocks", "etfs", "all")


def load(path=OUTPUT / "evaluation.json"):
    result = json.loads(Path(path).read_bytes())
    spec = protocol()
    if (result["protocol"] != PROTOCOL or result["seed"] != 11
            or not result["training_performed"] or not result["development_evaluated"]
            or result["development_used_for_selection"] or result["retired_test_access"]
            or result["performance_promotion"]
            or set(result["results"]) != {"training", "development"}
            or any(set(result["results"][period]) != set(ARMS)
                   for period in result["results"])):
        raise ValueError("frozen short-permission evaluation required")
    if spec["dataset"] != result["inputs"]["dataset"]:
        raise ValueError("declared short-permission dataset required")
    return result


def _pct(value):
    return f"{value:.2f}%"


def write_symbols(result, path, *, lineterminator="\r\n"):
    rows = []
    for period, cells in result["results"].items():
        for arm, cell in cells.items():
            for symbol, stats in cell["symbols"].items():
                rows.append(dict(period=period, arm=arm, symbol=symbol, **stats))
    path = Path(path)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator=lineterminator)
        writer.writeheader()
        writer.writerows(rows)
    return path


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
        "| Year | Holding | Always long | Control | Candidate | Candidate excess | Rising |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for year in years:
        holding = cell["holding"]["years"][year]
        candidate = cell["candidate"]["years"][year]
        lines.append(
            f"| {year} | {_pct(holding['net'])} | {_pct(cell['always_long']['years'][year]['net'])} | "
            f"{_pct(cell['control']['years'][year]['net'])} | {_pct(candidate['net'])} | "
            f"{candidate['excess']:+.2f} pp | `{holding['rising']}` |")
    return lines


def readme(result, *, session=None, evaluation_sha256=None):
    training = result["results"]["training"]
    holding = training["holding"]["groups"]["all"]
    control = training["control"]["groups"]["all"]
    candidate = training["candidate"]["groups"]
    etf_gap = candidate["etfs"]["holding_drawdown"] - candidate["etfs"]["drawdown"]
    outcome = "passed" if result["passed"] else "failed"
    lines = [
        "# Short-permission screen · December 31, 2026",
        "",
        f"**Seed 11 {outcome} the declared 2018–2020 screen.** Holding returned {_pct(holding['net'])}.",
        f"The seven-feature control returned {_pct(control['net'])}.",
        f"The short-permission candidate returned {_pct(candidate['all']['net'])}.",
        f"Candidate ETF mean drawdown was {candidate['etfs']['drawdown']:.2f}% versus "
        f"{candidate['etfs']['holding_drawdown']:.2f}% for holding"
        + (f", a {etf_gap:.2f}-point gap." if etf_gap > 0 else "."),
        "Reused 2021–2023 results stay exploratory. No promotion and no default-simulator change.",
        "",
        "[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/short_permission.json) ·",
        "[Evaluation](evaluation.json) · [Methods](../../docs/short-permission.md)",
        "",
        "## Decision",
        "",
        f"Screen passed: `{result['passed']}`.",
        f"Candidate: `{result['screen']['candidate']}`.",
        f"Window gates: `{result['screen']['window']}`.",
        f"Rising-year gates: `{result['screen']['rising_years']}`.",
        f"Control reproduced: `{result['control_reproduced']}`.",
        f"Next seeds: `{result['next_seeds']}`.",
        "",
        "The screen uses 2018–2020 stock and ETF means, median stock",
        "excess, mean drawdown and every rising training year. Declining",
        "stocks are an ex-post reporting cohort.",
        "",
    ]
    for period in ("training", "development"):
        intro = (
            "Training executions run from January 2, 2018 through December 2, 2020."
            if period == "training" else
            "Development uses the standard validation episodes: first fill on the session after January 4, 2021, last session November 30, 2023."
        )
        lines += [
            f"## {PERIODS[period]}",
            "",
            "Each account starts with $100,000. " + intro,
            "",
        ]
        lines += _table(result["results"][period])
        lines += ["", "Year slices stay reporting for development and score rising training years.", ""]
        lines += _year_table(result["results"][period])
        lines.append("")
    if session:
        lines += [f"Colab CPU session `{session}` fitted and evaluated seed 11."]
    if evaluation_sha256:
        lines += [f"Evaluation SHA256 `{evaluation_sha256}`."]
    lines += ["", "No orders.", ""]
    return "\n".join(lines)


def publish(evaluation=OUTPUT / "evaluation.json", *, session=None):
    result = load(evaluation)
    digest = checksum(evaluation)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_symbols(result, OUTPUT / "symbols.csv")
    text = readme(result, session=session, evaluation_sha256=digest)
    (OUTPUT / "README.md").write_text(text)
    return result


if __name__ == "__main__":
    publish()
