"""Offline complementarity diagnostic for existing one-session predictions."""

from collections import Counter
from itertools import combinations
import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation import carry_concentration, horizon_requests
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised import carry_spec, horizon_spec

ROOT = horizon_spec.ROOT
OUTPUT = ROOT / "results/indicator-overlap-2026-12-27/diagnostic.json"
SOURCES = {
    "one": (horizon_requests.STUDY, horizon_requests.EVALUATION, "horizon"),
    "separated": (carry_concentration.STUDY, carry_concentration.EVALUATION, "carry"),
    "momentum": (ROOT / "results/ema-smi-2026-12-27",
                 "5839e0d94ae883ccf9773918700b6a79f62c8851ff276e03a6387b71a57fb391", "momentum"),
    "swing": (ROOT / "results/swingtrend-2026-12-27",
              "f53972c859d8d32b848dd464a95ca45e6f641f536c7a6da097c766c83d45b9e8", "swing"),
}


def compare(a, b, actual):
    pred, sides = a
    other, requests = b
    if (pred.shape != other.shape or pred.shape != sides.shape or pred.shape != requests.shape
            or len(pred) < len(actual) or len(actual) < 2 or not np.isfinite([pred, other]).all()
            or not np.isfinite(actual).all() or not np.isin([sides, requests], [-1, 0, 1]).all()):
        raise ValueError("aligned finite forecasts, outcomes and requests required")
    residual = np.stack((pred[:len(actual)], other[:len(actual)])) - actual
    if np.any(np.std([pred, other], axis=1) == 0) or np.any(residual.std(axis=1) == 0):
        raise ValueError("nonconstant inputs required")
    return dict(prediction_correlation=float(np.corrcoef(pred, other)[0, 1]),
                residual_correlation=float(np.corrcoef(residual)[0, 1]),
                request_disagreements=int((sides != requests).sum()),
                sign_disagreements=int((np.sign(pred) != np.sign(other)).sum()),
                decisions=len(pred), scored=len(actual))


def restore(report, arm, directory, seed, panels):
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts" / directory
    previous, forecasts, sides = {}, [], []
    for year, ids in panels.items():
        name = f"{year}-{seed}" if arm == "one" else f"{year}-{arm}-{seed}"
        path = folder / (name + ".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("verified annual forecasts required")
        record = json.loads(path.read_bytes())
        if record["metadata"]["keys_sha256"] != digest(ids):
            raise ValueError("decision order changed")
        for key, pred, choices in zip(ids, record["forecast"], record["decisions"], strict=True):
            if arm != "separated":
                choices = choices[0]
            side = choices[previous.get(key[0], 1)+1]
            previous[key[0]] = side
            forecasts.append(pred[1]-pred[0])
            sides.append(side)
    cell = report["cells"][f"{arm}-{seed}"]
    if dict(Counter(map(str, sides))) != cell["requests"]:
        raise ValueError("frozen request counts changed")
    return np.asarray(forecasts), np.asarray(sides)


def economic_screen(cells, tolerance, minimum):
    """Necessary stock, ETF, median and drawdown criteria applied to each arm."""
    values = np.asarray([[c["groups"]["stock"]["excess_return"],
                          c["groups"]["etf"]["excess_return"],
                          c["groups"]["stock"]["median_excess_return"],
                          c["mean_max_drawdown"]-c["holding_drawdown"]] for c in cells])
    if values.shape != (3, 4) or not np.isfinite(values).all():
        raise ValueError("three complete economic comparisons required")
    passing = int((values >= -tolerance).all(axis=1).sum())
    averages = values.mean(axis=0)
    return dict(passed=bool(passing >= minimum and min(averages) >= -tolerance),
                passing_seeds=passing, stock_excess=averages[0], etf_excess=averages[1],
                median_excess=averages[2], drawdown_worsening=-averages[3])


def audit():
    spec = horizon_spec.protocol()
    root = ROOT / "data/datasets"

    def selected(key):
        return [r for r in read_dataset(root / key)["rows"] if int(r[2][:4]) in spec["years"]]

    rows, carry = selected(horizon_spec.PAYLOAD), selected(carry_spec.PAYLOAD)
    if any(a[:3] != b[:3] or (a[5] is not None and a[5][:2] != b[5][:2])
           for a, b in zip(rows, carry, strict=True)):
        raise ValueError("unmatched one-session outcomes")
    panels = {year: [r[:3] for r in rows if r[2][:4] == str(year)] for year in spec["years"]}
    actual = np.array([r[5][1]-r[5][0] for r in rows if r[5] is not None])
    if len(rows) != 19136 or len(actual) != 18876 or any(r[5] is not None for r in rows[len(actual):]):
        raise ValueError("expected common chronological panel")
    runs, hashes, screens = {}, {}, {}
    for arm, (study, expected, directory) in SOURCES.items():
        path = study / "evaluation.json"
        if checksum(path) != expected:
            raise ValueError("report changed")
        report = json.loads(path.read_bytes())
        if (report["dataset"] != spec["dataset"] or report["development_evaluated"]
                or report["retired_test_access"] or not report["cleanup_verified"]):
            raise ValueError("incompatible source")
        cells = [report["cells"][f"{arm}-{s}"] for s in spec["seeds"]]
        screens[arm] = economic_screen(cells, spec["tolerance"], spec["minimum_seeds"])
        hashes[arm] = expected
        runs[arm] = [restore(report, arm, directory, s, panels) for s in spec["seeds"]]
    pairs = {}
    for left, right in combinations(runs, 2):
        paired = list(zip(runs[left], runs[right], strict=True))
        # Trim each seed separately so missing terminal labels cannot shift the next seed.
        stats = [compare(x, y, actual) for x, y in paired]
        pairs[left + "/" + right] = dict(seeds=dict(zip(map(str, spec["seeds"]), stats, strict=True)),
                                        mean_forecast_correlation=float(np.mean([s["prediction_correlation"] for s in stats])),
                                        mean_residual_correlation=float(np.mean([s["residual_correlation"] for s in stats])),
                                        request_disagreement_rate=sum(s["request_disagreements"] for s in stats)
                                        / sum(s["decisions"] for s in stats))
    return dict(pairs=pairs, evaluations=hashes, economic_screens=screens, ensemble_fitted=False,
                policy_evaluated=False, training_performed=False, retired_test_access=False,
                development_evaluated=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
