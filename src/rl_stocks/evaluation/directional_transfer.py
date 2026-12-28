"""Describe transfer of both cash choices to all 85 stocks outside the fit."""

import json

from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation import directional_choice as choice
from rl_stocks.evaluation import stock_transfer as transfer
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_spec import PAYLOAD, ROOT

REFERENCE = "99550c3e5609edfdb7138ef3b2c19f7f39eb9d97174be0ce099722cabc9f62ee"
PRIOR = "bcb1b60f61548f8a778b3c6babddadceecb4eb7363297c782f7ff96920d3b60a"
OUTPUT = choice.OUTPUT.with_name("transfer.json")


def verify(result, reference, symbols, *, repeat):
    if (result["holding_sha256"] != reference["holding_sha256"]
            or set(result["transfer"]["symbols"]) != symbols or len(symbols) != 85
            or (repeat and result["paths_sha256"] != reference["paths_sha256"])):
        raise ValueError("unmatched transfer paths")


def scenarios(*, only=None):
    """Yield the two panels and a complete request table for each frozen comparison."""
    prior = transfer.STUDY / "transfer.json"
    if checksum(choice.OUTPUT) != REFERENCE or checksum(prior) != PRIOR:
        raise ValueError("verified directional and transfer results required")
    changed = json.loads(choice.OUTPUT.read_bytes())
    baseline = json.loads(prior.read_bytes())
    spec = choice.protocol()
    original_spec = transfer.protocol()
    if (changed["dataset"] != original_spec["dataset"] or changed["passed"]
            or any(spec[k] != original_spec[k] for k in ("period", "seeds"))):
        raise ValueError("same training dates, seeds and failed decision required")
    root = ROOT / "data/datasets"
    original, extra = transfer.panels(read_dataset(root / changed["dataset"]))
    calendar = next(iter(original.values()))["bars"]
    if [calendar[1]["session"], calendar[-1]["session"]] != spec["period"]:
        raise ValueError("fixed calendar required")
    data = read_dataset(root / PAYLOAD)
    windows, rows = transfer.transfer_rows(extra, calendar, transfer.context(data["rows"], original))
    del extra
    for arm in spec["arms"]:
        for label, policy in (("cash", None), ("directional", choice.directional)):
            if only is not None and only != f"{label}-{arm}":
                continue
            report, tables = transfer.forecasts(arm, data, original, rows, choice=policy)
            for seed in spec["seeds"]:
                name = f"{arm}-{seed}"
                table = tables.pop(seed)
                control = (report if policy is None else changed)["cells"][name]
                yield f"{label}-{name}", original, windows, table, control["paths_sha256"], baseline


def audit():
    cells = {}
    for key, original, windows, table, identity, baseline in scenarios():
        label, arm, seed = key.split("-")
        transfer.replay(original, {k: v for k, v in table.items() if k[0] in original}, identity)
        result = transfer.replay(windows, {k: v for k, v in table.items() if k[0] in windows})
        verify(result, baseline["cells"][f"separated-{seed}"], {e["symbol"] for e in windows.values()},
               repeat=arm == "separated" and label == "cash")
        result["original_paths_sha256"] = identity
        cells[key] = result
        print(key, "verified", flush=True)
    spec = choice.protocol()
    changed = json.loads(choice.OUTPUT.read_bytes())
    return dict(cells=cells, reference=REFERENCE, prior=PRIOR, dataset=changed["dataset"], period=spec["period"],
                symbol_columns=baseline["symbol_columns"], training_performed=False, development_evaluated=False,
                retired_test_access=False, performance_promotion=False, original_passed=changed["passed"])


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
