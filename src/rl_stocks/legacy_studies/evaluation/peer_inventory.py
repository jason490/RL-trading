"""Match actual entry fills with prior requests and previously exported decision tables."""

from collections import Counter, defaultdict
import json

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.evaluation.peer_requests import EVALUATION, STUDY
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.peer_spec import PAYLOAD, ROOT, protocol


def inventory(rows, events, forecasts):
    """Exclude initial entry. Count only actual next-session entries from a flat close."""
    by_date = defaultdict(list)
    for event in events:
        by_date[event["time"][:10]].append(event)
    counts = Counter()
    for i, (row, (pred, actions)) in enumerate(zip(rows, forecasts, strict=True)):
        prior = int(rows[i-1]["raw_action"][0]) if i else 1
        side = int(row["raw_action"][0])
        if actions[prior+1] != side:
            raise ValueError("prior request did not reproduce the original action")
        if not i:
            continue
        prev = rows[i-1]
        held = (prev["quantity"] > 0) - (prev["quantity"] < 0)
        if held == prior:
            continue
        counts["mismatch"] += 1
        counts["different_request_with_inventory"] += int(actions[held+1] != side)
        if held or not prior:
            continue
        previous_fills = by_date[prev["session"]]
        if not previous_fills or previous_fills[-1]["quantity"] != 0:
            continue
        reason = previous_fills[-1]["reason"]
        if reason not in ("holding_limit", "stop", "target_near", "target_far"):
            continue
        counts["after_mandatory_exit"] += 1
        fills = by_date[row["session"]]
        if not fills or side != prior:
            continue
        opening = fills[0]
        if opening["quantity"] != opening["delta"] or side * opening["quantity"] <= 0:
            raise ValueError("expected an entry fill from flat")
        counts["same_side_reentry"] += 1
        counts["after_" + reason] += 1
        counts["cash_ranked_first"] += int(max(pred[:2]) < 0)
        if actions[1] == 0:
            counts["flat_prior_requests_cash"] += 1
            counts["entry_fees_impact"] += opening["fee"] + opening["impact"]
    return counts


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("original peer evaluation required")
    report = json.loads(source.read_bytes())
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/peer"
    root = ROOT / "data/datasets"
    episodes = training_window(read_dataset(root / protocol()["dataset"]), original_panel_only=True)["episodes"]
    rows = read_dataset(root / PAYLOAD)["rows"]
    keys = {year: [r[:3] for r in rows if r[2][:4] == str(year)] for year in protocol()["years"]}
    cells = {}
    for name, cell in report["cells"].items():
        table, forecasts = {}, defaultdict(list)
        for year, ids in keys.items():
            path = folder / f"{year}-{name}.json"
            if checksum(path) != report["model_files"][path.name]:
                raise ValueError("accepted forecast changed")
            data = json.loads(path.read_bytes())
            if digest(ids) != data["metadata"]["keys_sha256"]:
                raise ValueError("decision order changed")
            for identity, pred, actions in zip(ids, data["forecast"], data["decisions"], strict=True):
                table[tuple(identity)] = actions
                forecasts[identity[0]].append((pred, actions))
        sides = requests(episodes, table)
        runs = {k: account(k, e, sides) for k, e in episodes.items()}
        if digest(runs) != cell["paths_sha256"]:
            raise ValueError("accepted account path changed")
        totals = Counter()
        for k, run in runs.items():
            totals.update(inventory(run["rows"], run["events"], forecasts[k]))
        cells[name] = dict(totals, noninitial_decisions=len(sides)-len(episodes),
                           paths_sha256=cell["paths_sha256"])
    return dict(evaluation_sha256=EVALUATION, cells=cells, training_performed=False,
                alternate_policy_evaluated=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "inventory.json", (json.dumps(audit(), indent=2, sort_keys=True) + "\n").encode())
