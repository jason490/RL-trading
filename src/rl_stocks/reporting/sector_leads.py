"""Compact public tables of paired forecast errors and block removal checks."""

import csv
from io import BytesIO, StringIO
import json

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import sector_leads_spec as study

OUTPUT = study.ROOT / "results/sector-leads-2026-12-30"
EVALUATION = "27842160f7928838323f92b102fbb96a0946948a02e73faeb53a23dc98b3cabf"


def load_report():
    path = OUTPUT / "evaluation.json"
    if checksum(path) != EVALUATION:
        raise ValueError("verified sector forecast results required")
    report = json.loads(path.read_bytes())
    if (report["protocol_sha256"] != study.PROTOCOL or report["retired_test_access"]
            or report["trading_evaluated"] or report["performance_promotion"]):
        raise ValueError("forecast-only protocol required")
    return report


def influences(report, group):
    symbols = study.protocol()[group]
    names = [k for k in report["pairs"] if k.startswith(group+"-")]
    weights = [report["diagnostics"][k]["dates"] for k in names]
    if len(names) != (9 if group == "main" else 3) or sum(weights) != 3*report["panels"][group]["dates"]:
        raise ValueError("every seed and year required")
    for source in symbols:
        for target in symbols:
            if source == target:
                continue
            cells = [report["pairs"][name][source+">"+target] for name in names]
            delta = [v["mse_gain_bp2"] for v in cells]
            absolute = [v["mean_abs_change_bp"] for v in cells]
            yield dict(panel=group, source=source, target=target, folds=len(names),
                       helpful_folds=sum(x > 0 for x in delta),
                       mean_abs_change_bp=round(float(np.average(absolute, weights=weights)), 6),
                       mse_gain_bp2=round(float(np.average(delta, weights=weights)), 6))


def table(report):
    out = StringIO()
    rows = [r for panel in ("main", "extended") for r in influences(report, panel)]
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def chart(report):
    import matplotlib.pyplot as plt

    panel = report["panels"]["main"]["results"]
    sectors = study.protocol()["main"]
    scores = np.array([[100*v["comparisons"]["own"]["sector_skill"][name] for name in sectors]
                       for v in panel.values()])
    mean = np.asarray([100*panel["mean"]["comparisons"]["own"]["sector_skill"][s] for s in sectors])
    fig, ax = plt.subplots(figsize=(9.7, 5.7), dpi=140)
    fig.subplots_adjust(left=.11, right=.9, bottom=.18, top=.78)
    fig.text(.045, .903, "Did other sectors help predict the next tradable return?",
             weight="bold", fontsize=16, color="#152e48")
    fig.text(.045, .841, "Reduction in squared error versus the target sector plus SPY   /   "
             "735 forecast dates   /   2018–2020", color="#425974", fontsize=10)
    order = np.argsort(mean)[::-1]
    ax.set_xlim(-4., 2.)
    ax.set_ylim(len(order)-.5, -.5)
    ax.set_yticks(range(len(order)), [sectors[i] for i in order])
    ax.axvline(0, color="#617589", lw=1)
    ax.axvline(1, color="#0b7569", lw=1, linestyle=":")
    ax.grid(True, axis="x", color="#e4e9ec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelcolor="#263c53")
    for j, i in enumerate(order):
        v = mean[i]
        color = "#006d61" if v > 0 else "#b24b1d"
        ax.plot([scores[:, i].min(), scores[:, i].max()], [j, j], lw=3., color=color)
        ax.scatter(v, j, s=52, color=color, zorder=4)
        ax.text(2.17, j, f"{v:+.2f}%", fontsize=10, ha="left", va="center", color=color)
    ax.set_xticks(range(-4, 3), [f"{i}%" for i in range(-4, 3)])
    fig.text(.048, .047, "Left of zero means larger errors. Dots use pooled losses. "
             "Lines show the range across three seeds.", color="#425974", fontsize=10)
    out = BytesIO()
    fig.savefig(out, format="png", facecolor="white")
    plt.close(fig)
    return out.getvalue()


if __name__ == "__main__":
    report = load_report()
    write_once(OUTPUT/"pairs.csv", table(report).encode())
    write_once(OUTPUT/"forecasts.png", chart(report))
