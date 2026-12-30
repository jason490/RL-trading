"""Test frozen panel forecasts against historical means, ridge and matched accounts."""

import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.evaluation.carry_concentration import concentration
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.horizon_requests import EVALUATION, STUDY
from rl_stocks.evaluation.peer import replay_cell
from rl_stocks.evaluation.peer_requests import sequences
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.panel import check
from rl_stocks.training.supervised.panel import folds, protocol


def errors(forecast, actual, prior):
    if (forecast.shape[1:] != (2,) or actual.shape[1:] != (2,) or not 0 < len(actual) <= len(forecast)
            or prior.shape != (2,) or not all(np.isfinite(x).all() for x in (forecast, actual, prior))):
        raise ValueError("finite paired panel targets required")

    def loss(residual):
        return float(np.square(residual[:, 1]-residual[:, 0]).sum())

    return dict(sse=loss(forecast[:len(actual)]-actual), prior_sse=loss(prior-actual),
                scored_dates=len(actual), forecasts=len(forecast))


def gate(cells, flows, constant, symbols, dates):
    return paired_gate(cells, flows, constant, symbols, dates, protocol())


def paired_gate(cells, flows, constant, symbols, dates, spec, losses=None):
    """Compare a candidate with its paired ridge control and constant exposure."""
    candidate = spec["arms"][1]
    expected = {f"{arm}-{s}" for arm in spec["arms"] for s in spec["seeds"]}
    if set(cells) != expected or set(flows) != expected | {"constant"}:
        raise ValueError("all paired panel replays required")

    def assess(seeds):
        candidates = [cells[f"{candidate}-{s}"] for s in seeds]
        controls = [cells[f"ridge-{s}"] for s in seeds]

        def annual(rows, key):
            return np.array([mean(r["yearly"][str(y)][key] for r in rows) for y in spec["years"]])

        loss = annual(candidates, "sse")
        ridge, prior = annual(controls, "sse"), annual(controls, "prior_sse")
        np.testing.assert_array_equal(prior, annual(candidates, "prior_sse"))
        if min(ridge.sum(), prior.sum()) <= 0:
            raise ValueError("positive reference loss required")
        wins = int(((loss < ridge) & (loss < prior)).sum())
        predictive = bool(wins >= spec["minimum_years"] and loss.sum() < min(ridge.sum(), prior.sum()))
        stress = {}
        if candidate == "huber":
            stress = overlap_check(losses, seeds, dates)
            predictive = predictive and all(v["passed"] for v in stress.values())
        net = mean(r["score"] for r in candidates)
        sensitivity = {}
        for name, score in (("ridge", mean(r["score"] for r in controls)), ("constant", constant["score"])):
            diff = np.mean([flows[f"{candidate}-{s}"] - flows[f"ridge-{s}" if name == "ridge" else name]
                            for s in seeds], axis=0)
            stats = concentration(diff, symbols, dates)
            np.testing.assert_allclose(stats["total_pp"], (net-score)*100, atol=1e-8, rtol=0)
            sensitivity[name] = stats
        stock, etf = [mean(r["groups"][g]["excess_return"] for r in candidates) for g in ("stock", "etf")]
        median = mean(r["groups"]["stock"]["median_excess_return"] for r in candidates)
        worse = mean(r["holding_drawdown"]-r["mean_max_drawdown"] for r in candidates)
        economic = (all(min(item["total_pp"], item["excluding_best_date_pp"]) > 1e-10
                        for item in sensitivity.values()) and min(stock, etf, median, -worse) >= -spec["tolerance"])
        return dict(passed=predictive and economic, predictive_passed=predictive, economic_passed=economic,
                    better_years=wins, **{candidate+"_vs_prior": float(1-loss.sum()/prior.sum()),
                                         candidate+"_vs_ridge": float(1-loss.sum()/ridge.sum())},
                    **({"overlap": stress} if stress else {}),
                    ridge_vs_prior=float(1-ridge.sum()/prior.sum()),
                    stock_excess=stock, etf_excess=etf, median_stock_excess=median,
                    drawdown_worsening=worse, sensitivity=sensitivity)

    individual = {str(s): assess([s]) for s in spec["seeds"]}
    average = assess(spec["seeds"])
    count = sum(v["passed"] for v in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def overlap_check(losses, seeds, dates):
    """Remove every target spanning one session, including its exit open."""
    from rl_stocks.evaluation.panel_overlap import sensitivity

    def pooled(arm):
        return np.mean([losses[f"{arm}-{s}"] for s in seeds], axis=0)

    model, prior = pooled("huber")
    ridge, reference = pooled("ridge")
    np.testing.assert_array_equal(prior, reference)
    stress = {}
    for name, base in (("prior", prior), ("ridge", ridge)):
        stats = sensitivity(model, base, dates, dates[0])
        reduction = stats["excluding_strongest"]["reduction"]
        stress[name] = dict(date=stats["strongest_date"], reduction=reduction,
                            passed=reduction is not None and reduction > 0)
    return stress


def evaluate(data, payload, folder):
    spec = protocol()
    if (digest(data) != spec["dataset"] or checksum(STUDY / "evaluation.json") != EVALUATION
            or checksum(STUDY / "errors.json") != spec["evidence_sha256"]):
        raise ValueError("fixed panel and horizon controls required")
    return _evaluate(data, payload, folder, spec, folds, STUDY)


def evaluate_robust(data, payload, folder):
    from rl_stocks.evaluation.panel_overlap import STUDY as previous
    from rl_stocks.training.supervised import robust, robust_spec

    spec = robust_spec.protocol()
    if digest(data) != spec["dataset"] or digest(robust_spec.preflight()) != digest(payload):
        raise ValueError("paired robust sources required")
    rows = [r for r in payload["rows"] if int(r[1][:4]) in spec["years"]]
    if [r[2] for r in rows] != [r[1] for r in rows[10:]] + [None]*10:
        raise ValueError("ten-session label releases required")
    return _evaluate(data, payload, folder, spec, robust.folds, previous)


def _evaluate(data, payload, folder, spec, batches, study):
    view = training_window(data, original_panel_only=True)
    episodes = view["episodes"]
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    if [dates[0], dates[-1]] != spec["period"] or sorted(episodes) != payload["accounts"]:
        raise ValueError("fixed panel accounts and dates required")
    symbols = [e["symbol"] for e in episodes.values()]
    stocks = set(symbols)-set(UNIVERSE)
    tables, yearly, logs = {}, {}, {}
    loss_parts = {}
    reference = json.loads((study / "evaluation.json").read_bytes())
    for key, meta, _, (xp, actual), _ in batches(payload):
        record = json.loads((folder / (key + ".json")).read_bytes())
        pred, decisions = check(record, meta, xp)
        year, name = str(meta["year"]), f"{meta['arm']}-{meta['seed']}"
        keys = [r[:2] for r in payload["rows"] if r[1][:4] == year]
        if digest(keys) != meta["keys_sha256"]:
            raise ValueError("changed panel timestamps")
        yearly.setdefault(name, {})[year] = errors(pred, actual, np.asarray(meta["prior"]))
        if "huber" in spec["arms"]:
            if meta["arm"] == "ridge" and checksum(folder / (key + ".json")) != reference["model_files"][key + ".json"]:
                raise ValueError("paired ridge export changed")
            losses = [np.square(err[:, 1] - err[:, 0]) for err in
                      (pred[:len(actual)]-actual, np.asarray(meta["prior"])-actual)]
            loss_parts.setdefault(name, []).append(np.stack(losses))
        table = tables.setdefault(name, {})
        for pair, chosen, forecast in zip(keys, decisions.tolist(), pred.tolist(), strict=True):
            logs.setdefault(name, []).append(("panel", forecast, chosen))
            for account in episodes:
                identity = (account, *pair)
                if identity in table:
                    raise ValueError("duplicate decision")
                table[identity] = chosen
    cells, flows = {}, {}
    base = {identity: [1, 1, 1] for identity in next(iter(tables.values()))}
    constant, flows["constant"] = replay_cell(view, base, {}, stocks, dates)
    if constant["paths_sha256"] != reference["constant_long"]["paths_sha256"]:
        raise ValueError("changed always-long control")
    for name, table in tables.items():
        cell, flows[name] = replay_cell(view, table, yearly[name], stocks, dates)
        cell["panel"] = sequences(logs[name])
        if {k: v*len(symbols) for k, v in cell["panel"]["requests"].items()} != cell["requests"]:
            raise ValueError("broadcast requests differ from panel")
        if loss_parts and name.startswith("ridge-") and cell["paths_sha256"] != reference["cells"][name]["paths_sha256"]:
            raise ValueError("paired ridge paths changed")
        cells[name] = cell
    losses = {name: np.concatenate(parts, axis=1) for name, parts in loss_parts.items()}
    return dict(cells=cells, constant_long=constant, holding_sha256=HOLDING,
                gates=paired_gate(cells, flows, constant, symbols, dates, spec, losses), development_evaluated=False,
                retired_test_access=False, performance_promotion=False)
