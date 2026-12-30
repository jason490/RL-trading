"""Public tables for the no-fit execution-gap diagnostic."""

from pathlib import Path
import csv
import json

from rl_stocks.core.files import write_once
from rl_stocks.evaluation.execution_gap import OUTPUT, PROTOCOL, protocol
from rl_stocks.inference.bundle import checksum

LABELS = {
    "holding": "Holding",
    "current": "Always long, current simulator",
    "no_holding_limit": "Always long, no 20-session exit",
    "no_target_zones": "Always long, no target-zone exits",
    "neither": "Always long, neither constraint",
}
PERIODS = {
    "training": "2018–2020",
    "development": "2021–2023",
}


def load(path=OUTPUT / "replay.json"):
    result = json.loads(Path(path).read_bytes())
    spec = protocol()
    if (result["protocol"] != PROTOCOL or result["training_performed"]
            or not result["development_evaluated"] or result["retired_test_access"]
            or result["performance_promotion"]
            or set(result["results"]) != {"training", "development"}
            or any(set(result["results"][period]) != set(spec["arms"])
                   for period in result["results"])
            or result["decision"]["development_used_for_decision"]):
        raise ValueError("frozen execution-gap replay required")
    return result


def _pct(value):
    return f"{value:.2f}%"


def write_symbols(result, path):
    rows = []
    for period, cells in result["results"].items():
        for arm, cell in cells.items():
            for symbol, stats in cell["symbols"].items():
                rows.append(dict(period=period, arm=arm, **stats))
    path = Path(path)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _table(cell, spec):
    lines = [
        "| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Flat sessions | Holding-limit exits | Target exits | Stops | Costs | Short | Decliners | Positive with short |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in spec["arms"]:
        for group in spec["groups"]:
            row = cell[arm]["groups"][group]
            target = row["target_near"] + row["target_far"]
            short = "—" if arm == "holding" else f"{row['short']:+.2f} pp"
            lines.append(
                f"| {LABELS[arm]} | {group} | {_pct(row['net'])} | {_pct(row['holding'])} | "
                f"{row['excess']:+.2f} pp | {row['drawdown']:.2f}% | {row['holding_drawdown']:.2f}% | "
                f"{row['flat_sessions']:.1f} | {row['holding_limit']:.2f} | {target:.2f} | "
                f"{row['stops']:.2f} | ${row['costs']:.0f} | {short} | {row['decliners']} | "
                f"{row['positive_and_short']} |")
    return lines


def readme(result, *, session=None, replay_sha256=None):
    spec = protocol()
    decision = result["decision"]
    training = result["results"]["training"]
    current = training["current"]["groups"]["all"]
    holding = training["holding"]["groups"]["all"]
    lines = [
        "# Always-long execution gap · December 30, 2026",
        "",
        f"**On 2018–2020, always-long under the current simulator returned {_pct(current['net'])}.**",
        f"Matched holding returned {_pct(holding['net'])}. The declared next study is",
        f"`{decision['next_study']}`. Reused 2021–2023 results stay exploratory.",
        "This measurement does not promote a rule, change gates or mutate the",
        "frozen default simulator.",
        "",
        "[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/execution_gap.json) ·",
        "[Replay](replay.json) · [Methods](../../docs/execution-gap.md)",
        "",
        "## Decision",
        "",
        f"Always-long matches holding: `{decision['matched_holding']}`.",
        f"2018–2020 all-panel deficit versus holding: {decision['deficit']:.2f} points.",
        "Recovered share of that deficit:",
        "",
        f"- No 20-session exit: {decision['recovered']['no_holding_limit']:.2f}",
        f"- No target-zone exits: {decision['recovered']['no_target_zones']:.2f}",
        f"- Neither constraint: {decision['recovered']['neither']:.2f}",
        "",
        "The decision uses only 2018–2020 stock and ETF means. Declining stocks",
        "are an ex-post reporting cohort.",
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
        lines += _table(result["results"][period], spec)
        lines.append("")
    if session:
        lines += [f"Colab CPU session `{session}` replayed the fixed paths."]
    if replay_sha256:
        lines += [f"Replay SHA256 `{replay_sha256}`."]
    lines += ["", "No orders.", ""]
    return "\n".join(lines)


def publish(replay=OUTPUT / "replay.json", *, session=None):
    result = load(replay)
    digest = checksum(replay)
    write_symbols(result, OUTPUT / "symbols.csv")
    text = readme(result, session=session, replay_sha256=digest)
    (OUTPUT / "README.md").write_text(text)
    evaluation = dict(protocol=PROTOCOL, decision=result["decision"],
                      results={period: {arm: cell["groups"]
                                        for arm, cell in cells.items()}
                               for period, cells in result["results"].items()},
                      session=session, replay_sha256=digest)
    payload = json.dumps(evaluation, sort_keys=True, separators=(",", ":")).encode()
    target = OUTPUT / "evaluation.json"
    if target.exists():
        if target.read_bytes() != payload:
            target.write_bytes(payload)
    else:
        write_once(target, payload)
    return result


if __name__ == "__main__":
    publish()
