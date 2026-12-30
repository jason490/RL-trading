"""Public tables for the open-hold supervised and PPO comparison."""

from pathlib import Path
import csv
import json

from rl_stocks.core.files import write_once
from rl_stocks.evaluation.open_hold_spec import OUTPUT, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum

LABELS = {
    "holding": "Holding",
    "always_long": "Always long",
    "supervised": "Supervised ridge",
    "ppo_selected": "PPO selected",
    "ppo_final": "PPO final",
}
PERIODS = {
    "training": "2018–2020",
    "development": "2021–2023",
}
ARMS = ("holding", "always_long", "supervised", "ppo_selected", "ppo_final")
GROUPS = ("stocks", "etfs", "all")


def load(path=OUTPUT / "evaluation.json"):
    result = json.loads(Path(path).read_bytes())
    spec = protocol()
    if (result["protocol"] != PROTOCOL or result["seed"] != spec["rl"]["seed_screen"]
            or not result["training_performed"] or not result["development_evaluated"]
            or result["development_used_for_selection"] or result["retired_test_access"]
            or result["performance_promotion"]
            or set(result["results"]) != {"training", "development"}
            or any(set(result["results"][period]) != set(ARMS)
                   for period in result["results"])):
        raise ValueError("frozen open-hold comparison required")
    return result


def _pct(value):
    return f"{value:.2f}%"


def write_symbols(result, path):
    rows = []
    for period, cells in result["results"].items():
        for arm, cell in cells.items():
            for symbol, stats in cell["symbols"].items():
                rows.append(dict(period=period, arm=arm, symbol=symbol, **stats))
    path = Path(path)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _table(cell):
    lines = [
        "| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Decliners | Positive with short |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for group in GROUPS:
            row = cell[arm]["groups"][group]
            short = "—" if arm == "holding" else f"{row['short']:+.2f} pp"
            lines.append(
                f"| {LABELS[arm]} | {group} | {_pct(row['net'])} | {_pct(row['holding'])} | "
                f"{row['excess']:+.2f} pp | {row['drawdown']:.2f}% | {row['holding_drawdown']:.2f}% | "
                f"${row['costs']:.0f} | {short} | {row['decliners']} | "
                f"{row['positive_and_short']} |")
    return lines


def readme(result, *, session=None, evaluation_sha256=None):
    training = result["results"]["training"]
    holding = training["holding"]["groups"]["all"]
    supervised = training["supervised"]["groups"]
    ppo = training["ppo_selected"]["groups"]["all"]
    etf_gap = supervised["etfs"]["holding_drawdown"] - supervised["etfs"]["drawdown"]
    lines = [
        "# Open-hold supervised and PPO comparison · December 30, 2026",
        "",
        f"**Seed 11 failed the declared 2018–2020 screen.** Holding returned {_pct(holding['net'])}.",
        f"The supervised ridge returned {_pct(supervised['all']['net'])} and beat holding on",
        "mean net return, but ETF mean drawdown was "
        f"{etf_gap:.2f} points worse than holding.",
        f"PPO selected and final weights both returned {_pct(ppo['net'])}.",
        "The hypothesis is closed without seeds 23 or 37. Reused 2021–2023",
        "results stay exploratory. No promotion and no default-simulator change.",
        "",
        "[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/open_hold_compare.json) ·",
        "[Evaluation](evaluation.json) · [Methods](../../docs/open-hold-compare.md)",
        "",
        "## Decision",
        "",
        f"Screen passed: `{result['passed']}`.",
        f"Supervised: `{result['screen']['supervised']}`.",
        f"PPO selected: `{result['screen']['ppo_selected']}`.",
        f"PPO final: `{result['screen']['ppo_final']}`.",
        f"Selected checkpoint: {result['selected_steps']} transitions.",
        "Checkpoint 2018–2020 mean net returns: "
        + ", ".join(f"{steps}={score:.2f}%" for steps, score in result["training_scores"].items())
        + ".",
        "",
        "The screen uses only 2018–2020 stock and ETF means, median stock",
        "excess and mean drawdown. Declining stocks are an ex-post reporting",
        "cohort. Always-long under the open-hold contract reproduced the",
        "execution-gap path without the 20-session exit.",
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
        lines.append("")
    if session:
        lines += [f"Colab CPU session `{session}` trained and evaluated seed 11."]
    if evaluation_sha256:
        lines += [f"Evaluation SHA256 `{evaluation_sha256}`."]
    lines += ["", "No orders.", ""]
    return "\n".join(lines)


def publish(evaluation=OUTPUT / "evaluation.json", *, session=None):
    result = load(evaluation)
    digest = checksum(evaluation)
    write_symbols(result, OUTPUT / "symbols.csv")
    text = readme(result, session=session, evaluation_sha256=digest)
    (OUTPUT / "README.md").write_text(text)
    return result


if __name__ == "__main__":
    publish()
