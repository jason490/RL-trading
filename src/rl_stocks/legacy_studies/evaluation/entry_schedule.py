"""Paired sensitivity of the always-long reference to all first-cycle starts."""

import json
from math import isclose
from statistics import mean, median

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.evaluation.exposure_attribution import STUDY, aggregate, reconcile, requests
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.distribution_spec import ROOT, protocol

REFERENCE = "5873294b951a025c229006e8def859ad190398790d833d459fe3126cfd75de26"
FIELDS = ("net", "holding", "excess", "overnight", "intraday", "dividends", "costs",
          "overnight_flat_holding", "overnight_flat_protection", "overnight_flat_both")


def shifted(episode, offset):
    if (type(offset) is not int or offset not in range(20) or episode["split"] != "train"
            or any(len(episode[k]) != 737 for k in ("bars", "atr", "features"))):
        raise ValueError("fixed training history and first-cycle start required")
    return {**episode, **{k: episode[k][offset:] for k in ("bars", "atr", "features")}}


def summarize(values):
    if len(values) != 20:
        raise ValueError("all twenty starts required")
    return dict(mean=mean(values), median=median(values), minimum=min(values), maximum=max(values),
                negative=sum(v < 0 for v in values))


def audit():
    path = STUDY / "exposure-attribution.json"
    if checksum(path) != REFERENCE or SimulationConfig().max_holding != 20:
        raise ValueError("original exposure audit and holding cycle required")
    reference = json.loads(path.read_bytes())["arms"]["constant_long"]
    dataset = protocol()["dataset"]
    episodes = training_window(read_dataset(ROOT / "data/datasets" / dataset), original_panel_only=True)["episodes"]
    sessions = [b["session"] for b in next(iter(episodes.values()))["bars"]]
    if any([b["session"] for b in e["bars"]] != sessions for e in episodes.values()):
        raise ValueError("matching sessions required")
    starts = []
    for offset in range(20):
        panel = {k: shifted(e, offset) for k, e in episodes.items()}
        sides = requests(panel, None)
        runs = {k: account(k, e, sides) for k, e in panel.items()}
        if not offset and digest(runs) != reference["paths_sha256"]:
            raise ValueError("original control path changed")
        rows = {e["symbol"]: reconcile(e, runs[k], start_offset=offset) for k, e in panel.items()}
        if len(rows) != 26 or not set(UNIVERSE) <= rows.keys():
            raise ValueError("original 26-symbol panel required")
        groups = {}
        for name, etf in (("all", None), ("stock", False), ("etf", True)):
            subset = [r for s, r in rows.items() if etf is None or (s in UNIVERSE) == etf]
            metrics = aggregate(subset)
            if not offset and any(not isclose(metrics[k], v, abs_tol=1e-10)
                                  for k, v in reference["groups"][name].items()):
                raise ValueError("original control attribution changed")
            groups[name] = {k: metrics[k] for k in (*FIELDS, "max_error")}
            groups[name]["median_excess"] = median(r["excess"] for r in subset)
        starts.append(dict(offset=offset, first_execution=sessions[offset+1], sessions=736-offset, groups=groups))
    summary = {g: {k: summarize([s["groups"][g][k] for s in starts]) for k in (*FIELDS, "median_excess")}
               for g in ("all", "stock", "etf")}
    return dict(source_sha256=REFERENCE, dataset=dataset, through=sessions[-1], starts=starts,
                summary=summary, unit="percentage points of initial capital, max_error in dollars",
                training_performed=False, retired_test_access=False, development_evaluated=False)


if __name__ == "__main__":
    result = audit()
    write_once(STUDY / "entry-schedule.json", (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(result["summary"]["all"]["excess"])
