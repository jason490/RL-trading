"""Check the saved coefficients, replay both windows, and diagnose training tails."""
import json
from statistics import mean

from rl_stocks.core.contracts import canonical
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.leave_long import evaluate_period, panels, screen
from rl_stocks.evaluation.leave_long_spec import OUTPUT, PROTOCOL, ROOT, protocol
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.leave_long import HORIZON, action, advantages, predict


def tail_diagnostic(episodes, models):
    """Daily decision opportunities only. No parameter selection or refitting."""
    observations = []
    for episode in episodes.values():
        bars = episode["bars"]
        for i in range(len(bars) - HORIZON - 1):
            model = models[max("2018", bars[i]["session"][:4])]
            forecasts = predict(model, episode["features"][i])
            cash, _ = advantages(bars[i+1:i+HORIZON+2])
            observations.append((cash, action(*forecasts)[0], float(forecasts[0])))
    observations.sort(reverse=True)
    tail = observations[:len(observations)//10]
    return dict(decisions=len(observations), exits=sum(side != 1 for _, side, _ in observations),
                worst_decile=len(tail), worst_decile_exits=sum(side != 1 for _, side, _ in tail),
                worst_decile_cash_advantage=mean(cash for cash, _, _ in tail),
                worst_decile_cash_forecast=mean(pred for _, _, pred in tail))


def verify():
    path = OUTPUT / "evaluation.json"
    receipt = json.loads((OUTPUT / "completion.json").read_bytes())
    result = json.loads(path.read_bytes())
    spec = protocol()
    if (receipt["files"]["evaluation.json"] != checksum(path)
            or result["protocol"] != PROTOCOL or result["inputs"] != spec):
        raise ValueError("unverified evaluation")
    windows = panels(read_dataset(ROOT / "data/datasets" / spec["dataset"]), spec)
    trials = [result, *result["confirmations"]]
    expected = spec["seeds"] if result["screen"]["passed"] else [11]
    if ([t["seed"] for t in trials] != expected
            or result["passed"] != all(t["screen"]["passed"] for t in trials)
            or bool(result["zero_fee"]) != result["passed"]):
        raise ValueError("confirmation or replay gate mismatch")
    for trial in trials:
        for period, episodes in windows.items():
            models = trial["models"][period]
            for key, model in models["candidate"].items():
                if model["last_label"] > "2020-12-02" or (key != "frozen" and model["last_label"] >= key + "-01-01"):
                    raise ValueError("label cutoff violated")
            actual = evaluate_period(episodes, models, spec["year_slices"][period], spec)
            if canonical(actual) != canonical(trial["results"][period]):
                raise ValueError(f"replay mismatch for {period}")
            if period == "training" and screen(actual, spec) != trial["screen"]:
                raise ValueError("screen mismatch")
    return tail_diagnostic(windows["training"], result["models"]["training"]["candidate"])


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
