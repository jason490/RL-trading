"""Decompose accepted forecast errors without changing or fitting predictions."""

from collections import defaultdict
import json

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.payoff_data import split, validate
from rl_stocks.training.supervised.payoff_runner import check_record
from rl_stocks.training.supervised.payoff_spec import PAYLOAD, PROTOCOL, ROOT, protocol


def components(keys, errors, panel_size=26):
    """Within each decision and starting scenario, isolate cross-symbol mean error."""
    groups = defaultdict(list)
    for index, (symbol, start, first, end, history) in enumerate(keys):
        groups[start, first, end, history].append((symbol, index))
    if (not groups or errors.shape != (len(keys), 2) or not np.isfinite(errors).all()
            or len({k[0] for k in keys}) != panel_size):
        raise ValueError("aligned finite two-action errors required")
    common = np.empty_like(errors, dtype=float)
    for group in groups.values():
        if len(group) != panel_size or len({symbol for symbol, _ in group}) != panel_size:
            raise ValueError("complete same-date scenario panel required")
        indices = [i for _, i in group]
        common[indices] = errors[indices].mean(axis=0)
    result = dict(common=float(np.square(common).sum()),
                  within=float(np.square(errors - common).sum()), total=float(np.square(errors).sum()))
    np.testing.assert_allclose(result["common"] + result["within"], result["total"], atol=1e-12, rtol=1e-12)
    return result


def diagnose(study, session):
    report = json.loads((study / "evaluation.json").read_bytes())
    if (report["protocol_sha256"] != PROTOCOL or report["payload"] != PAYLOAD
            or report["session"] != session.name or not report["cleanup_verified"]
            or report["acceptance_sha256"] != checksum(session / "acceptance.json")
            or report["gates"]["passed"] or report["retired_test_access"] or report["development_evaluated"]):
        raise ValueError("completed failed payoff study required")
    data = validate(read_dataset(ROOT / "data/datasets" / PAYLOAD))
    results = {}
    for year in protocol()["years"]:
        _, (xp, y, sides), keys, norm = split(data["rows"], year)
        for seed in protocol()["seeds"]:
            name = f"{year}-{seed}.json"
            path = session / "retrieved/artifacts/payoffs" / name
            if checksum(path) != report["model_files"][name]:
                raise ValueError("accepted payoff file changed")
            record = json.loads(path.read_bytes())
            meta = record["metadata"]
            if canonical(meta["normalizer"]) != canonical(norm) or meta["keys_sha256"] != digest(keys):
                raise ValueError("normalization drift")
            _, forecast = check_record(record, meta, xp)
            control = np.asarray(meta["position_means"])[sides + 1]
            values = {k: components(keys, v - y) for k, v in (("control", control), ("forest", forecast))}
            original = report["cells"][str(seed)]["yearly"][str(year)]
            for k, ref in (("forest", "sse"), ("control", "control_sse")):
                np.testing.assert_allclose(values[k]["total"], original[ref], atol=1e-12, rtol=1e-12)
            results.setdefault(str(seed), {})[str(year)] = values
    totals = {model: {k: sum(year[model][k] for cell in results.values() for year in cell.values())
                      for k in ("common", "within", "total")} for model in ("forest", "control")}
    difference = {k: totals["forest"][k] - totals["control"][k] for k in totals["control"]}
    return dict(evaluation_sha256=checksum(study / "evaluation.json"), cells=results, totals=totals,
                excess_sse=difference, prediction_changes=False, fitting=False,
                development_evaluated=False, retired_test_access=False)
