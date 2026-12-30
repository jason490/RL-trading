"""Public tables for the frozen 22-stock transfer diagnostic."""

from pathlib import Path
import csv
import json

from rl_stocks.core.files import write_once
from rl_stocks.data.validation.expanded_transfer import PROTOCOL, ROOT, protocol
from rl_stocks.inference.bundle import checksum

OUTPUT = ROOT / "results/expanded-transfer-2026-12-30"
LABELS = {
    "one": "One session",
    "cash-daily": "Daily + cash",
    "directional-daily": "Daily L/S",
    "cash-separated": "Separated + cash",
    "directional-separated": "Separated L/S",
    "policy": "Policy trees",
}


def load(path=OUTPUT / "replay.json"):
    result = json.loads(Path(path).read_bytes())
    spec = protocol()
    if (result["protocol"] != PROTOCOL or result["training_performed"]
            or result["development_evaluated"] or result["retired_test_access"]
            or result["performance_promotion"] or set(result["results"]) != {"complete", "shorter"}
            or any(set(result["results"][panel]) != set(spec["arms"]) for panel in result["results"])):
        raise ValueError("frozen transfer replay required")
    return result


def _pct(value):
    return f"{value:.2f}%"


def write_symbols(result, path):
    rows = []
    for panel, cells in result["results"].items():
        holding = next(iter(cells.values()))["symbols"]
        for symbol, stats in holding.items():
            rows.append(dict(panel=panel, model="holding", symbol=symbol,
                             sector=result["coverage"][symbol]["sector"],
                             net=stats["holding"], holding=stats["holding"],
                             drawdown=stats["holding_drawdown"], short="",
                             costs="", ahead=""))
        for arm, cell in cells.items():
            for symbol, stats in cell["symbols"].items():
                rows.append(dict(panel=panel, model=arm, symbol=symbol,
                                 sector=result["coverage"][symbol]["sector"],
                                 net=stats["net"], holding=stats["holding"],
                                 drawdown=stats["drawdown"], short=stats["short"],
                                 costs=stats["costs"], ahead=int(stats["ahead"])))
    path = Path(path)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def readme(result, *, session=None, replay_sha256=None):
    spec = protocol()
    complete = result["results"]["complete"]
    shorter = result["results"]["shorter"]
    hold = complete["policy"]["summary"]["holding"]
    lines = [
        "# Frozen models on 22 additional November stocks · December 30, 2026",
        "",
        f"**Holding returned {_pct(hold)} on the 20 full-history names.**",
        "All six frozen models trailed that matched holding path. Policy trees",
        f"came closest at {_pct(complete['policy']['summary']['net'])} with mean",
        f"drawdown {complete['policy']['summary']['drawdown']:.2f}% versus",
        f"{complete['policy']['summary']['holding_drawdown']:.2f}% for holding.",
        "The two shorter listings, DOW and FOX, are reported separately.",
        "This is a frozen diagnostic. No fitting, threshold change, model",
        "reselection or promotion followed.",
        "",
        "[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/expanded_transfer.json) ·",
        "[Replay](replay.json) · [Methods](../../docs/expanded-transfer.md)",
        "",
        "## Full-history names",
        "",
        "Each account starts with $100,000. Results cover January 2, 2018",
        "through December 2, 2020 after costs. Seeds 11, 23 and 37 are averaged",
        "per symbol, then symbols are averaged equally. These 20 stocks listed",
        "early enough for the same policy-tree anchors as the original panel.",
        "",
        "| Model | Net | Holding | Drawdown | vs hold DD | Short | Ahead | Ahead all seeds | Without best month |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Holding | {_pct(hold)} | {_pct(hold)} | {complete['policy']['summary']['holding_drawdown']:.2f}% | — | — | — | — | — |",
    ]
    for arm in spec["arms"]:
        row = complete[arm]["summary"]
        lines.append(
            f"| {LABELS[arm]} | {_pct(row['net'])} | {_pct(row['holding'])} | "
            f"{row['drawdown']:.2f}% | {row['drawdown']-row['holding_drawdown']:+.2f} pp | "
            f"{row['short']:+.2f} pp | {row['ahead']}/{row['n']} | {row['ahead_all']}/{row['n']} | "
            f"{row['without_best_month']:+.2f} pp |")
    lines += [
        "",
        "Without-best-month is the remaining paired excess after removing the",
        "strongest calendar month's contribution. Short is the mean short-side",
        "contribution. Declining stocks are an ex-post reporting cohort only.",
        "",
        "| Model | Seed 11 | Seed 23 | Seed 37 | Mean costs | Decliners | Positive with short gains |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in spec["arms"]:
        row = complete[arm]["summary"]
        seeds = complete[arm]["paired"]
        lines.append(
            f"| {LABELS[arm]} | {_pct(100*seeds['11']['net'])} | {_pct(100*seeds['23']['net'])} | "
            f"{_pct(100*seeds['37']['net'])} | ${row['costs']:.0f} | {row['decliners']} | "
            f"{row['positive_and_short']} |")
    hold_short = shorter["policy"]["summary"]["holding"]
    lines += [
        "",
        "## Shorter listings",
        "",
        f"DOW and FOX start on the August 6, 2019 policy anchor. Holding returned {_pct(hold_short)}.",
        "These two names do not share 2018 with the full-history panel and are",
        "never pooled with it.",
        "",
        "| Model | Net | Holding | Drawdown | Short | Ahead |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Holding | {_pct(hold_short)} | {_pct(hold_short)} | {shorter['policy']['summary']['holding_drawdown']:.2f}% | — | — |",
    ]
    for arm in spec["arms"]:
        row = shorter[arm]["summary"]
        lines.append(
            f"| {LABELS[arm]} | {_pct(row['net'])} | {_pct(row['holding'])} | "
            f"{row['drawdown']:.2f}% | {row['short']:+.2f} pp | {row['ahead']}/{row['n']} |")
    lines += [
        "",
        "## Ticker leaders",
        "",
        "Leaders are descriptive. Ties keep every matching name. Holding can",
        "lead a symbol.",
        "",
        "| Panel | Symbol | Sector | Leader |",
        "| --- | --- | --- | --- |",
    ]
    for panel in ("complete", "shorter"):
        for symbol, leaders in result["best"][panel].items():
            lines.append(
                f"| {panel} | {symbol} | {result['coverage'][symbol]['sector']} | "
                f"{', '.join(leaders)} |")
    if session:
        lines += ["", f"Colab CPU session `{session}` replayed the frozen weights."]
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
    return result


if __name__ == "__main__":
    publish()
