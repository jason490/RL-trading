"""Compare frozen switching decisions under prior requests and actual closing positions."""

import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import Simulator
from rl_stocks.evaluation.carry_concentration import concentration
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.downside import replay
from rl_stocks.evaluation.peer import replay_cell
from rl_stocks.evaluation.peer_requests import EVALUATION, STUDY
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.peer_spec import PAYLOAD, ROOT, protocol as parent

PROTOCOL = "fc2ce661100cbbf4792c1ad518e39ea3999a195fbb56c88fbc98716aa9849a0b"


def protocol():
    path = ROOT / "configs/experiments/inventory_replay.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("inventory protocol changed")
    return json.loads(path.read_bytes())


def decisions(episodes, table):
    """Generate the changed path before independent replay of the resulting requests."""
    fixed = {}
    for key, episode in episodes.items():
        sim = Simulator()
        bars = [Bar(**b) for b in episode["bars"]]
        for i, (before, after) in enumerate(zip(bars, bars[1:])):
            shares = sim.portfolio.quantity
            prior = (shares > 0) - (shares < 0) if i else 1
            identity = key, before.available_time, after.available_time
            side = table[identity][prior+1]
            fixed[identity] = [side]*3
            sim.advance([side, 1., 1., 1.], before, after, episode["atr"][i])
    if set(fixed) != set(table):
        raise ValueError("incomplete replay alignment")
    return fixed


def gate(pairs, constant, symbols, dates):
    spec = protocol()
    if set(pairs) != set(spec["seeds"]):
        raise ValueError("all paired seeds required")

    def check(batch):
        panel = np.mean([p[2] for p in batch], axis=0)
        sensitivity = concentration(panel, symbols, dates)
        gain = mean(v["score"]-ref["score"] for v, ref, _ in batch)
        np.testing.assert_allclose(gain*100, sensitivity["total_pp"], atol=1e-8, rtol=0)
        saving = mean(ref["mean_costs"]-v["mean_costs"] for v, ref, _ in batch)
        stock, etf = [mean(v["groups"][g]["excess_return"] for v, _, _ in batch) for g in ("stock", "etf")]
        median = mean(v["groups"]["stock"]["median_excess_return"] for v, _, _ in batch)
        worse = mean(v["holding_drawdown"]-v["mean_max_drawdown"] for v, _, _ in batch)
        above = mean(v["score"] for v, _, _ in batch) - constant["score"]
        passed = (min(above, gain, saving, sensitivity["excluding_best_date_pp"]) > 0
                  and min(stock, etf, median, -worse) >= -spec["tolerance"])
        return dict(passed=passed, gain=gain, gain_constant=above, cost_saving=saving,
                    stock_excess=stock, etf_excess=etf, median_stock_excess=median,
                    drawdown_worsening=worse, sensitivity=sensitivity)

    individual = {str(s): check([p]) for s, p in pairs.items()}
    average = check(list(pairs.values()))
    count = sum(v["passed"] for v in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def audit():
    spec = protocol()
    path = STUDY / "evaluation.json"
    if checksum(path) != EVALUATION or EVALUATION != spec["evaluation"]:
        raise ValueError("original peer report required")
    report = json.loads(path.read_bytes())
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/peer"
    root = ROOT / "data/datasets"
    view = training_window(read_dataset(root / parent()["dataset"]), original_panel_only=True)
    episodes = view["episodes"]
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    if [dates[0], dates[-1]] != spec["period"]:
        raise ValueError("fixed training period required")
    symbols = [e["symbol"] for e in episodes.values()]
    stocks = set(symbols) - set(UNIVERSE)
    rows = read_dataset(root / PAYLOAD)["rows"]
    keys = {y: [r[:3] for r in rows if r[2][:4] == str(y)] for y in parent()["years"]}
    constant = replay(view, stocks, {})
    if constant["paths_sha256"] != report["constant_long"]["paths_sha256"]:
        raise ValueError("always-long control changed")
    cells, gates = {}, {}
    for arm in spec["arms"]:
        pairs = {}
        for seed in spec["seeds"]:
            name = f"{arm}-{seed}"
            table = {}
            for year, ids in keys.items():
                path = folder / f"{year}-{name}.json"
                if checksum(path) != report["model_files"][path.name]:
                    raise ValueError("accepted forecast changed")
                data = json.loads(path.read_bytes())
                if digest(ids) != data["metadata"]["keys_sha256"]:
                    raise ValueError("decision order changed")
                table.update(zip(map(tuple, ids), data["decisions"], strict=True))
            control, previous = replay_cell(view, table, {}, stocks, dates)
            if control["paths_sha256"] != report["cells"][name]["paths_sha256"]:
                raise ValueError("prior-request paths changed")
            cell, actual = replay_cell(view, decisions(episodes, table), {}, stocks, dates)
            del cell["yearly"]
            cell["control_paths_sha256"] = control["paths_sha256"]
            cells[name] = cell
            pairs[seed] = cell, control, actual-previous
        gates[arm] = gate(pairs, constant, symbols, dates)
    return dict(evaluation_sha256=EVALUATION, protocol_sha256=PROTOCOL, holding_sha256=HOLDING,
                gates=gates, cells=cells, passed=all(v["passed"] for v in gates.values()),
                training_performed=False, development_evaluated=False, retired_test_access=False,
                performance_promotion=False)


if __name__ == "__main__":
    result = audit()
    write_once(STUDY / "inventory-replay.json",
               (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print("Passed", result["passed"])
