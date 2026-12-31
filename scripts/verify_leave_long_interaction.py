"""Verify saved leave-long interaction weights, full-window replay, and training tails."""

import json
from statistics import mean

from rl_stocks.core.contracts import canonical
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.leave_long_interaction import evaluate_period, panels, screen
from rl_stocks.evaluation.leave_long_interaction_spec import (
    OUTPUT,
    PROTOCOL,
    ROOT,
    parent_evaluation,
    protocol,
)
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.leave_long import predict as predict_parent
from rl_stocks.training.supervised.leave_long_interaction import (
    HORIZON,
    action,
    advantages,
    predict,
)


def tail_diagnostic(episodes, models, parent_models):
    """Daily decision opportunities only. No parameter selection or refitting."""
    observations = []
    for episode in episodes.values():
        bars = episode["bars"]
        for i in range(len(bars) - HORIZON - 1):
            fold = max("2018", bars[i]["session"][:4])
            forecasts = predict(models[fold], episode["features"][i])
            parent_forecasts = predict_parent(parent_models[fold], episode["features"][i])
            cash, _ = advantages(bars[i + 1:i + HORIZON + 2])
            observations.append((
                cash,
                action(*forecasts)[0],
                float(forecasts[0]),
                action(*parent_forecasts)[0],
            ))
    observations.sort(reverse=True)
    tail = observations[:len(observations) // 10]
    return dict(
        decisions=len(observations),
        exits=sum(side != 1 for _, side, _, _ in observations),
        parent_exits=sum(pside != 1 for _, _, _, pside in observations),
        worst_decile=len(tail),
        worst_decile_exits=sum(side != 1 for _, side, _, _ in tail),
        parent_worst_decile_exits=sum(pside != 1 for _, _, _, pside in tail),
        worst_decile_cash_advantage=mean(cash for cash, _, _, _ in tail),
        worst_decile_cash_forecast=mean(pred for _, _, pred, _ in tail),
    )


def verify():
    path = OUTPUT / "evaluation.json"
    receipt = json.loads((OUTPUT / "completion.json").read_bytes())
    result = json.loads(path.read_bytes())
    spec = protocol(ROOT)
    parent_spec = spec["parent"]
    parent_eval = parent_evaluation(ROOT)
    if (receipt["files"]["evaluation.json"] != checksum(path)
            or result["protocol"] != PROTOCOL
            or result["inputs"] != spec):
        raise ValueError("unverified interaction evaluation")
    windows = panels(read_dataset(ROOT / "data/datasets" / spec["dataset"]), parent_spec)
    trials = [result, *result["confirmations"]]
    expected = parent_spec["seeds"] if result["screen"]["passed"] else [11]
    if ([t["seed"] for t in trials] != expected
            or result["passed"] != all(t["screen"]["passed"] for t in trials)
            or bool(result["zero_fee"]) != result["passed"]):
        raise ValueError("confirmation or replay gate mismatch")
    for trial in trials:
        for period, episodes in windows.items():
            models = trial["models"][period]
            for key, model in models["candidate"].items():
                if (model["last_label"] > "2020-12-02"
                        or (key != "frozen" and model["last_label"] >= key + "-01-01")
                        or len(model["weights"]) != 9):
                    raise ValueError("label cutoff or interaction design violated")
            actual = evaluate_period(episodes, models, parent_spec["year_slices"][period], parent_spec)
            if canonical(actual) != canonical(trial["results"][period]):
                raise ValueError(f"replay mismatch for {period}")
            if period == "training" and screen(actual, parent_spec, parent_eval) != trial["screen"]:
                raise ValueError("screen mismatch")
    return tail_diagnostic(
        windows["training"],
        result["models"]["training"]["candidate"],
        result["models"]["training"]["parent_candidate"],
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
