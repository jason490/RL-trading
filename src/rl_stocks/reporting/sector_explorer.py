"""Render the verified sector audit without reading provider data or model weights."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from rl_stocks.core.files import write_once
from rl_stocks.data.universe.config import SECTORS
from rl_stocks.evaluation.sector_diagnostics import OUTPUT, PROTOCOL, ROOT

TEMPLATE = ROOT / "scripts/templates/sector_explorer.html"
LOCAL = ROOT / "artifacts/public" / OUTPUT.name
LABELS = {"one": "One session", "cash-daily": "Daily + cash",
          "directional-daily": "Daily L/S", "cash-separated": "Separated + cash",
          "directional-separated": "Separated L/S", "holding": "Hold"}
MAIN = "directional-separated"


def csv_table(report):
    rows = []
    for group in ("original", "transfer", "etfs"):
        for key in report["membership"][group]:
            stats = report["summary"][key]
            values = {a: stats[a]["net"] for a in report["arms"]}
            values["holding"] = stats[MAIN]["holding"]
            sector = next((s for s in SECTORS if key in report["membership"].get(group+"/"+s, [])),
                          "diversified")
            best = [name for name, v in values.items() if v == max(values.values())]
            row = dict(symbol=key, group=group, retrospective_sector=sector, best_net=" / ".join(best))
            row.update({k+"_pct": round(v, 6) for k, v in values.items()})
            x = stats[MAIN]
            row.update(separated_ls_excess_pp=round(x["excess"], 6),
                       separated_ls_without_june_pp=round(x["without_june"], 6),
                       separated_ls_seeds_ahead=sum(v > x["holding"] for v in x["seed_net"]),
                       separated_ls_drawdown_pct=round(x["drawdown"], 6),
                       holding_drawdown_pct=round(x["holding_drawdown"], 6),
                       separated_ls_short_pp=round(x["short"], 6))
            if "policy" in stats:
                for name, record in stats.items():
                    row[name+"_best_month"] = record["strongest_month"]
                    row[name+"_excess_without_best_month_pp"] = round(record["without_best_month"], 6)
                    row[name+"_seeds_ahead"] = sum(v > record["holding"] for v in record["seed_net"])
                    row[name+"_drawdown_pct"] = round(record["drawdown"], 6)
            rows.append(row)
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def page(report, *, labels=LABELS):
    template = TEMPLATE.read_text()
    if template.count("__AUDIT__") != 1:
        raise ValueError("single data slot required")
    kept = ("net", "holding", "excess", "drawdown", "holding_drawdown", "short", "costs",
            "ahead", "ahead_all", "n", "without_june", "annual", "seed_net",
            "strongest_month", "without_best_month")
    if list(labels) != [*report["arms"], "holding"]:
        raise ValueError("ordered model and baseline labels required")
    compact = {name: {a: {k: r[k] for k in kept} for a, r in group.items()}
               for name, group in report["summary"].items()}
    payload = dict(labels=labels, groups=report["membership"], rows=compact, seeds=report["seeds"])
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return template.replace("__AUDIT__", raw.replace("<", "\\u003c"))


def chart(report, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    groups = report["summary"]
    items = sorted([(s.replace("_", " ").capitalize(), groups["transfer/"+s][MAIN])
                    for s in SECTORS], key=lambda x: -x[1]["excess"])
    fig, ax = plt.subplots(figsize=(10.6, 6.25), dpi=145)
    fig.subplots_adjust(left=.255, right=.825, top=.76, bottom=.155)
    fig.text(.04, .926, "How much of the lead came from June 2020?", fontsize=19, weight="bold")
    fig.text(.04, .87, "85 additional stocks  /  Separated ridge, long or short  /  "
             "Jan 2018 to Dec 2, 2020", fontsize=11, color="#425974")
    ax.set_yticks(range(len(items)), labels=[label for label, _ in items], fontsize=10)
    ax.set_ylim(len(items)-.5, -.5)
    ax.set_xlim(-17, 45)
    ax.axvline(0, color="#5a6b7e", linewidth=1.1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    ax.grid(True, axis="x", color="#e4e8ed")
    ax.tick_params(length=0, pad=7, labelcolor="#20344e")
    ax.spines[:].set_visible(False)
    for i, (_, r) in enumerate(items):
        x, y = r["excess"], r["without_june"]
        ax.plot([x, y], [i, i], color="#bac8d3", lw=2.7, zorder=2)
        ax.scatter([x], [i], s=62, c="#026d63", zorder=4, label="Full period" if not i else None)
        ax.scatter([y], [i], s=46, marker="D", facecolors="white", edgecolors="#b74d14",
                   linewidths=1.5, zorder=4, label="Without June’s contribution" if not i else None)
        ax.text(51, i, f"{r['ahead']} / {r['n']}", fontsize=10, ha="center", va="center",
                color="#24364c")
    ax.text(51, -1., "Beat holding", ha="center", color="#425974", fontsize=10, weight="bold")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.045, 1.003), fontsize=10)
    fig.text(.04, .044, "Difference from holding in percentage points. Three seeds averaged per "
             "stock. Removing June leaves later trades unchanged.", color="#425974", fontsize=9)
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    write_once(output, buf.getvalue())


def render(source=OUTPUT, local=LOCAL):
    report = json.loads((source/"breadth.json").read_bytes())
    if report["protocol"] != PROTOCOL or report["arms"] != list(LABELS)[:-1]:
        raise ValueError("registered matched results required")
    write_once(source/"symbols.csv", csv_table(report).encode())
    write_once(local/"explorer.html", page(report).encode())
    chart(report, source/"sectors.png")
    print(local/"explorer.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--local", type=Path, default=LOCAL)
    args = parser.parse_args()
    render(args.source, args.local)
