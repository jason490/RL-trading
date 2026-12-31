"""Public tables for the frozen latest-year observation."""

from pathlib import Path
import csv
import json

from rl_stocks.evaluation.latest_year_observation_spec import OUTPUT, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum

LABELS = {
    "holding": "Holding",
    "always_long": "Always long",
    "ridge": "Seven-feature ridge",
    "learned_exposure": "Learned exposure",
    "spy_context": "SPY-context ridge",
    "hold_switch": "Hold-or-switch ridge",
}
ARMS = ("holding", "always_long", "ridge", "learned_exposure", "spy_context", "hold_switch")
GROUPS = ("stocks", "etfs", "all")


def load(path=OUTPUT / "evaluation.json"):
    result = json.loads(Path(path).read_bytes())
    spec = protocol()
    if (result["protocol"] != PROTOCOL or result["training_performed"]
            or result["used_for_selection"] or not result["retired_test_access"]
            or result["can_pass_screen"] or result["performance_promotion"]
            or set(result["results"]) != {"observation"}
            or set(result["results"]["observation"]) != set(ARMS)):
        raise ValueError("frozen latest-year observation required")
    if spec["snapshot"] != result["snapshot"]:
        raise ValueError("declared latest-year snapshot required")
    return result


def _pct(value):
    return f"{value:.2f}%"


def write_symbols(result, path):
    rows = []
    for arm, cell in result["results"]["observation"].items():
        for symbol, stats in cell["symbols"].items():
            rows.append(dict(period="observation", arm=arm, symbol=symbol, **stats))
    path = Path(path)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _table(cell):
    lines = [
        "| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Exposure | Switches | Decliners | Positive with short |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for group in GROUPS:
            row = cell[arm]["groups"][group]
            short = "—" if arm == "holding" else f"{row['short']:+.2f} pp"
            exposure = "—" if row["mean_abs_exposure"] is None else f"{row['mean_abs_exposure']:.2f}"
            switches = "—" if row.get("switches") is None else f"{row['switches']:.1f}"
            lines.append(
                f"| {LABELS[arm]} | {group} | {_pct(row['net'])} | {_pct(row['holding'])} | "
                f"{row['excess']:+.2f} pp | {row['drawdown']:.2f}% | {row['holding_drawdown']:.2f}% | "
                f"${row['costs']:.0f} | {short} | {exposure} | {switches} | {row['decliners']} | "
                f"{row['positive_and_short']} |")
    return lines


def readme(result, *, evaluation_sha256=None):
    cell = result["results"]["observation"]
    holding = cell["holding"]["groups"]["all"]
    ridge = cell["ridge"]["groups"]["all"]
    switched = cell["hold_switch"]["groups"]["all"]
    lines = [
        "# Frozen latest-year observation · December 31, 2026",
        "",
        "**This diagnostic cannot pass a screen or select a model.** Holding returned "
        f"{_pct(holding['net'])} on completed 2026 sessions through December 30.",
        f"The frozen seven-feature ridge returned {_pct(ridge['net'])}.",
        f"The frozen hold-or-switch candidate returned {_pct(switched['net'])}.",
        "December 30 is included because Yahoo later published a finite close.",
        "December 31 is not yet a completed session.",
        "No fitting, selection, promotion or orders.",
        "",
        "[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/latest_year_observation.json) ·",
        "[Evaluation](evaluation.json) · [Methods](../../docs/latest-year-observation.md)",
        "",
        "## Decision",
        "",
        "Used for selection: `False`.",
        "Can pass a screen: `False`.",
        "Training performed: `False`.",
        "",
        "The observation uses already fitted development weights. Reused 2024+",
        "bars remain unused for checkpoint selection. Declining stocks are an",
        "ex-post reporting cohort. The hold-or-switch hypothesis stays unused",
        "for promotion after its seed-11 screen.",
        "",
        "## 2026",
        "",
        "Each account starts with $100,000. The first decision is January 2, 2026.",
        "The last completed session is December 30, 2026. Warmup bars from 2024–2025",
        "supply causal features only.",
        "",
    ]
    lines += _table(cell)
    lines.append("")
    if evaluation_sha256:
        lines += [f"Evaluation SHA256 `{evaluation_sha256}`."]
    lines += ["", "No orders.", ""]
    return "\n".join(lines)


def publish(evaluation=OUTPUT / "evaluation.json"):
    result = load(evaluation)
    digest = checksum(evaluation)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_symbols(result, OUTPUT / "symbols.csv")
    (OUTPUT / "README.md").write_text(readme(result, evaluation_sha256=digest))
    return result


if __name__ == "__main__":
    publish()
