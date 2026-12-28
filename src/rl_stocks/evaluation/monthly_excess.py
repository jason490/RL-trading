"""Concentration of matched trading gains across the 36 retained month endpoints."""

import json

import numpy as np

from rl_stocks.core.files import write_once
from rl_stocks.evaluation import directional_choice as choice
from rl_stocks.evaluation import directional_transfer as transfer
from rl_stocks.evaluation.drawdown_windows import SOURCE
from rl_stocks.inference.bundle import checksum

MONTHS = [f"{y}-{m:02d}" for y in (2018, 2019, 2020) for m in range(1, 13)]
OUTPUT = choice.ROOT / "results/monthly-excess-2026-12-28/diagnostic.json"


def curve(record):
    history = record["history"]
    values = history["monthly_cumulative"]
    if sorted(values) != MONTHS or history["columns"] not in (["carry", "buy_hold"], ["model", "buy_hold"]):
        raise ValueError("complete matched months required")
    x = np.asarray([values[k] for k in MONTHS])
    if x.shape != (36, 2) or not np.isfinite(x).all() or np.any(x <= -1):
        raise ValueError("finite positive account equity required")
    if "score" in record:
        held = sum(g["count"]*g["buy_hold_return"] for g in record["groups"].values())/26
        expected = [record["score"], held]
    else:
        expected = [record["net"], record["holding"]]
    np.testing.assert_allclose(x[-1], expected, atol=1e-12, rtol=0)
    return x


def describe(panel):
    if panel.shape != (36, 2) or not np.isfinite(panel).all():
        raise ValueError("36 paired return endpoints required")
    excess = 100*(panel[:, 0]-panel[:, 1])
    gains = np.diff(excess, prepend=0.)
    order = np.argsort(-gains, kind="stable")
    quarter = gains.reshape(12, 3).sum(axis=1)
    rolling = excess[11:] - np.r_[0., excess[:-12]]
    return dict(net=panel[-1, 0]*100, holding=panel[-1, 1]*100, excess=excess[-1],
                positive_months=int((gains > 0).sum()), positive_quarters=int((quarter > 0).sum()),
                positive_12_month_windows=int((rolling > 0).sum()), strongest=MONTHS[order[0]],
                weakest=MONTHS[order[-1]], strongest_quarter=MONTHS[3*quarter.argmax()],
                without_strongest=excess[-1]-gains.max(), without_three=excess[-1]-gains[order[:3]].sum(),
                without_strongest_quarter=excess[-1]-quarter.max(),
                excluding_march=excess[-1]-gains[MONTHS.index("2020-03")],
                without_2020=excess[23], monthly_pp=dict(zip(MONTHS, gains.tolist(), strict=True)))


def audit():
    documents = {}
    for name, path, expected in (("cash", choice.STUDY/"evaluation.json", choice.EVALUATION),
                                 ("directional", choice.OUTPUT, transfer.REFERENCE),
                                 ("transfer", transfer.OUTPUT, SOURCE)):
        if checksum(path) != expected:
            raise ValueError("fixed monthly path archive required")
        documents[name] = json.loads(path.read_bytes())["cells"]
    spec = choice.protocol()
    results = {}
    for panel in ("original", "transfer"):
        holding = None
        arms = {}
        for mode in ("cash", "directional"):
            for arm in spec["arms"]:
                curves = {}
                for seed in spec["seeds"]:
                    name = f"{arm}-{seed}"
                    base = documents[mode][name]
                    other = documents["transfer"][f"{mode}-{name}"]
                    if other["original_paths_sha256"] != base["paths_sha256"]:
                        raise ValueError("mismatched paths")
                    x = curve(base if panel == "original" else other["transfer"])
                    if holding is not None and not np.array_equal(holding, x[:, 1]):
                        raise ValueError("passive history changed")
                    holding = x[:, 1]
                    curves[str(seed)] = x
                average = np.mean(list(curves.values()), axis=0)
                arms[f"{mode}-{arm}"] = dict(seeds={s: describe(x) for s, x in curves.items()},
                                             seed_mean=describe(average))
        results[panel] = arms
    return dict(panels=results, cash_sha256=choice.EVALUATION, directional_sha256=transfer.REFERENCE,
                transfer_sha256=SOURCE, training_performed=False, performance_promotion=False,
                development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(OUTPUT, (json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2)+"\n").encode())
