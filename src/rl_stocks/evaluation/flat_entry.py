"""One fixed entry-hurdle ablation on verified Colab forecasts and actual inventory."""

from collections import Counter
import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import Bar, UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.evaluation.carry_concentration import concentration
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.downside import replay
from rl_stocks.evaluation.inventory_replay import decisions
from rl_stocks.evaluation.peer import replay_cell
from rl_stocks.evaluation.peer_requests import EVALUATION, STUDY
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.carry import predict
from rl_stocks.training.supervised.carry_data import outcome_details
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.peer import folds
from rl_stocks.training.supervised.peer_spec import PAYLOAD, ROOT, protocol as parent

PROTOCOL = "e1b6b42303bb8fc0ddb5070fc7d283121f9e788905364f7445ea7abf34dd6a84"


def protocol():
    path = ROOT / "configs/experiments/flat_entry_replay.json"
    if checksum(path) != PROTOCOL:
        raise ValueError("fixed entry-cost comparison required")
    spec = json.loads(path.read_bytes())
    if spec["evaluation"] != EVALUATION or spec["invested_margin"] != parent()["margin"]:
        raise ValueError("original decision margin required")
    return spec


def label_costs(episodes, rows):
    observed = {tuple(r[:3]): r[5] for r in rows if r[2][:4] in ("2018", "2019", "2020") and r[5] is not None}
    samples = {"short": [], "long": []}
    for key, episode in episodes.items():
        bars = [Bar(**b) for b in episode["bars"]]
        for i in range(len(bars)-2):
            identity = key, bars[i].available_time, bars[i+1].available_time
            y, fees = outcome_details(*bars[i:i+3], episode["atr"][i])
            if observed.pop(identity) != y:
                raise ValueError("simulated forecast label changed")
            for arm, charges in zip(samples, fees, strict=True):
                samples[arm].append(charges)
    if observed:
        raise ValueError("unmatched scored labels")
    scale = 10000/SimulationConfig().initial_equity
    return {arm: dict(rows=len(costs), no_fill=sum(c["fills"] == 0 for c in costs),
                      mean_bps={k: mean(c[k] for c in costs)*scale for k in ("fees", "impact", "borrow")})
            for arm, costs in samples.items()}


def remove_entry_hurdle(p, original):
    """Only replace the flat-prior column. Retain the original short, cash, long tie order."""
    spec = protocol()
    if (p.shape != (parent()["replicates"], len(original), 4) or not np.isfinite(p).all()
            or original.shape != (p.shape[1], 3) or not np.isin(original, [-1, 0, 1]).all()):
        raise ValueError("paired finite predictions and aligned decisions required")
    values = np.stack((p[:, :, 0], np.zeros_like(p[:, :, 0]), p[:, :, 1]), axis=-1)
    averages, dispersion = values.mean(axis=0), values.std(axis=0)

    def flat(margin):
        allowed = averages > dispersion + margin
        allowed[:, 1] = True
        return np.where(allowed, averages, -np.inf).argmax(axis=1) - 1

    if not np.array_equal(flat(spec["invested_margin"]), original[:, 1]):
        raise ValueError("flat control decisions changed")
    changed = original.copy()
    changed[:, 1] = flat(spec["entry_margin"])
    reasons = np.select([averages.max(axis=1) <= 0, changed[:, 1] == 0, original[:, 1] == 0],
                        ["no_positive_mean", "uncertainty", "fixed_margin"], default="entered")
    return changed, reasons.tolist()


def tables(payload, report, folder):
    out = {}
    for key, meta, _, (xp, _), _ in folds(payload):
        path = folder / (key + ".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("accepted forecast changed")
        record = json.loads(path.read_bytes())
        _, old = check_record(record, meta, xp)
        new, labels = remove_entry_hurdle(predict(record["weights"], xp), old)
        ids = [r[:3] for r in payload["rows"] if r[2][:4] == str(meta["year"])]
        if digest(ids) != meta["keys_sha256"]:
            raise ValueError("unaligned forecasts")
        base, variant, reasons = out.setdefault(f"{meta['arm']}-{meta['seed']}", ({}, {}, {}))
        for identity, a, b, reason in zip(ids, old.tolist(), new.tolist(), labels, strict=True):
            ident = tuple(identity)
            if ident in base:
                raise ValueError("duplicate forecast")
            base[ident], variant[ident], reasons[ident] = a, b, reason
    return out


def control_decisions(episodes, original, variant, reasons):
    counts = Counter()
    fixed = {}
    for key, ep in episodes.items():
        bars = [Bar(**b) for b in ep["bars"]]
        sim = Simulator()
        for i, (before, after) in enumerate(zip(bars, bars[1:])):
            ident = key, before.available_time, after.available_time
            shares = sim.portfolio.quantity
            prior = (shares > 0)-(shares < 0) if i else 1
            side = original[ident][prior+1]
            if prior == 0:
                counts[reasons[ident]] += 1
                counts["flat"] += 1
                counts["changed_direction"] += int(side*variant[ident][1] < 0)
            fixed[ident] = [side]*3
            sim.advance([side, 1., 1., 1.], before, after, ep["atr"][i])
    if set(fixed) != set(original):
        raise ValueError("forecast coverage mismatch")
    return fixed, dict(counts)


def gate(pairs, constant, symbols, dates):
    spec = protocol()
    if set(pairs) != set(spec["seeds"]):
        raise ValueError("paired seeds required")

    def check(batch):
        panel = np.mean([p[3] for p in batch], axis=0)
        sensitivity = concentration(panel, symbols, dates)
        gain = mean(v["score"]-ref["score"] for v, ref, _, _ in batch)
        np.testing.assert_allclose(gain*100, sensitivity["total_pp"], rtol=0, atol=1e-8)
        vs_request = mean(v["score"]-req["score"] for v, _, req, _ in batch)
        rows = [v[0] for v in batch]
        above = mean(v["score"] for v in rows) - constant["score"]
        stock, etf = [mean(v["groups"][g]["excess_return"] for v in rows) for g in ("stock", "etf")]
        median = mean(v["groups"]["stock"]["median_excess_return"] for v in rows)
        worse = mean(v["holding_drawdown"]-v["mean_max_drawdown"] for v in rows)
        passed = (min(gain, above, vs_request, sensitivity["excluding_best_date_pp"]) > 0
                  and min(stock, etf, median, -worse) >= -spec["tolerance"])
        return dict(passed=passed, gain_inventory=gain, gain_request=vs_request, gain_constant=above,
                    stock_excess=stock, etf_excess=etf, median_stock_excess=median,
                    drawdown_worsening=worse, sensitivity=sensitivity)

    individual = {str(seed): check([p]) for seed, p in pairs.items()}
    average = check(list(pairs.values()))
    count = sum(v["passed"] for v in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def audit():
    spec = protocol()
    path = STUDY / "evaluation.json"
    prior = STUDY / "inventory-replay.json"
    if checksum(path) != EVALUATION or checksum(prior) != spec["control"]:
        raise ValueError("verified prior reports required")
    report, controls = (json.loads(f.read_bytes()) for f in (path, prior))
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/peer"
    root = ROOT / "data/datasets"
    view = training_window(read_dataset(root / parent()["dataset"]), original_panel_only=True)
    episodes = view["episodes"]
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    if [dates[0], dates[-1]] != spec["period"]:
        raise ValueError("fixed training period required")
    symbols = [e["symbol"] for e in episodes.values()]
    stocks = set(symbols) - set(UNIVERSE)
    payload = read_dataset(root / PAYLOAD)
    expenses = label_costs(episodes, payload["rows"])
    data = tables(payload, report, folder)
    constant = replay(view, stocks, {})
    if constant["paths_sha256"] != report["constant_long"]["paths_sha256"]:
        raise ValueError("always-long control changed")
    cells, gates = {}, {}
    for arm in spec["arms"]:
        pairs = {}
        for seed in spec["seeds"]:
            name = f"{arm}-{seed}"
            original, variant, reasons = data[name]
            fixed, counts = control_decisions(episodes, original, variant, reasons)
            control, previous = replay_cell(view, fixed, {}, stocks, dates)
            if control["paths_sha256"] != controls["cells"][name]["paths_sha256"]:
                raise ValueError("inventory control changed")
            cell, actual = replay_cell(view, decisions(episodes, variant), {}, stocks, dates)
            del cell["yearly"]
            cell.update(control_paths_sha256=control["paths_sha256"], control_flat_decisions=counts)
            cells[name] = cell
            pairs[seed] = cell, control, report["cells"][name], actual-previous
        gates[arm] = gate(pairs, constant, symbols, dates)
    return dict(evaluation_sha256=EVALUATION, control_sha256=spec["control"], protocol_sha256=PROTOCOL,
                label_costs=expenses, holding_sha256=HOLDING, gates=gates, cells=cells,
                passed=all(v["passed"] for v in gates.values()), training_performed=False,
                development_evaluated=False, retired_test_access=False, performance_promotion=False)


if __name__ == "__main__":
    result = audit()
    write_once(STUDY / "flat-entry.json",
               (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(result["label_costs"], result["passed"])
