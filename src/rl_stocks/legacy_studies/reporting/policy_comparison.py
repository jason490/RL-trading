"""Six frozen models, holding and sector winner stability on disjoint symbols."""

import csv
from io import BytesIO, StringIO
import json
from pathlib import Path

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.data.universe.config import SECTORS
from rl_stocks.evaluation.policy_breadth import EVALUATION, OUTPUT, source
from rl_stocks.evaluation.policy_trees import RIDGE, reference
from rl_stocks.inference.bundle import checksum
from rl_stocks.reporting.sector_explorer import LABELS, csv_table, page
from rl_stocks.training.supervised import policy_trees_spec as spec

BREADTH = "08b9c4bbbc5261074d96463c266fa90514155f381f5061e0b33aad6ba552df66"
LOCAL = spec.ROOT / "artifacts/public" / OUTPUT.name
COMBINED = {a: v for a, v in LABELS.items() if a != "holding"}
COMBINED.update(policy="Policy trees", holding="Hold")
GROUPS = {"original": "22 original stocks", "etfs": "4 broad ETFs", "transfer": "85 additional stocks"}


def comparison():
    original, _ = reference(spec.protocol())
    path = OUTPUT/"breadth.json"
    if checksum(path) != BREADTH:
        raise ValueError("reviewed policy breadth required")
    policy = json.loads(path.read_bytes())
    if (policy["matched"] != RIDGE or policy["evaluation"] != EVALUATION
            or policy["protocol"] != spec.PROTOCOL or policy["retired_test_access"]
            or policy["summary"].keys() != original["summary"].keys()):
        raise ValueError("complete matched policy paths required")
    for group, scores in original["summary"].items():
        row = policy["summary"][group]
        if any(abs(v["holding"]-row["holding"]) > 1e-9 or v["n"] != row["n"] for v in scores.values()):
            raise ValueError("inconsistent matched controls")
        scores["policy"] = row
    original["arms"].append("policy")
    return original


def leaders(rows):
    values = {a: v["net"] for a, v in rows.items()}
    values["holding"] = next(iter(rows.values()))["holding"]
    return [a for a, v in values.items() if v == max(values.values())]


def stability(report):
    """Retrospective rank agreement only. No trades are placed on the grouped returns."""
    out = StringIO()
    records = []
    for sector in SECTORS:
        panels = [report["summary"][p+"/"+sector] for p in ("original", "transfer")]
        original, transfer = map(leaders, panels)
        group = panels[1]
        row = next(iter(group.values()))
        record = dict(sector=sector, original_winners=" / ".join(original), additional_stocks=row["n"],
                      additional_winners=" / ".join(transfer), overlap=bool(set(original) & set(transfer)))
        for name in COMBINED:
            record[name+"_pct"] = round(row["holding"] if name == "holding" else group[name]["net"], 6)
        for name, scores in group.items():
            record[name+"_ahead"] = scores["ahead"]
            record[name+"_ahead_all"] = scores["ahead_all"]
            record[name+"_strongest_month"] = scores["strongest_month"]
            record[name+"_without_best_month_pp"] = round(scores["without_best_month"], 6)
        records.append(record)
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()


def curves(report):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), dpi=140, sharey=True)
    fig.subplots_adjust(left=.072, right=.97, wspace=.22, top=.72, bottom=.20)
    fig.text(.042, .903, "Smaller losses in March 2020, uneven returns across groups", fontsize=18,
             weight="bold", color="#142d47")
    fig.text(.042, .835, "Cumulative net returns   /   January 2018 to December 2, 2020   /   "
             "Equal initial dollars per instrument", fontsize=11, color="#405973")
    for ax, (group, title) in zip(axes, GROUPS.items(), strict=True):
        paths = []
        for seed in report["seeds"]:
            history = report["results"][str(seed)][group]["policy"]["history"]["monthly_cumulative"]
            if len(history) != 36 or list(history) != sorted(history):
                raise ValueError("ordered 36-month account paths required")
            paths.append([[0., 0.]]+list(history.values()))
        values = np.asarray(paths)*100
        x = np.arange(values.shape[1])
        guess = values[:, :, 0]
        ax.axhline(0., lw=1, color="#92a8b6")
        ax.fill_between(x, guess.min(axis=0), guess.max(axis=0), color="#b1ded5", alpha=.65,
                        lw=0, label="Range across three seeds")
        ax.plot(x, guess.mean(axis=0), color="#006c61", lw=2.1, label="Policy trees")
        ax.plot(x, values[0, :, 1], color="#bd5518", lw=1.85, label="Holding")
        ax.set_title(title, fontsize=12, loc="left", weight="bold", color="#203b50")
        ax.set_xlim(0, 36)
        ax.set_xticks([0, 12, 24, 36], ["Start", "Dec ’18", "Dec ’19", "Dec ’20"])
        ax.tick_params(length=0, pad=6, labelsize=9, colors="#425974")
        ax.grid(axis="y", color="#dde5ee", lw=.7)
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .021), frameon=False, ncol=3)
    out = BytesIO()
    fig.savefig(out, format="png", facecolor="white")
    plt.close(fig)
    return out.getvalue()


def render(local=LOCAL):
    matched = comparison()
    write_once(OUTPUT/"symbols.csv", csv_table(matched).encode())
    write_once(OUTPUT/"sectors.csv", stability(matched).encode())
    write_once(OUTPUT/"returns.png", curves(source()))
    write_once(Path(local)/"explorer.html", page(matched, labels=COMBINED).encode())
    print(Path(local)/"explorer.html")


if __name__ == "__main__":
    render()
