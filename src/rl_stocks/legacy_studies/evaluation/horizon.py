"""Compare two frozen horizons with paired bootstrap forecasts and identical execution."""

import json
from statistics import mean

import numpy as np

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.evaluation.carry_concentration import concentration
from rl_stocks.evaluation.carry_errors import rank_correlation
from rl_stocks.evaluation.direction_classifiers import HOLDING
from rl_stocks.evaluation.downside import replay
from rl_stocks.evaluation.peer import replay_cell
from rl_stocks.evaluation.peer_requests import EVALUATION, STUDY
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_runner import check_horizons
from rl_stocks.training.supervised.horizon import folds, protocol


def errors(ids, forecast, actual, prior, stocks):
    if len(ids) != len(forecast) or not 0 < len(actual) <= len(ids):
        raise ValueError("aligned forecast rows required")
    pred = forecast[:len(actual)]
    return dict(rows=len(actual), predictions=len(forecast),
                sse=float(np.square(pred-actual).sum()), prior_sse=float(np.square(prior-actual).sum()),
                ranks=rank_correlation(ids[:len(actual)], pred, actual, stocks))


def gate(cells, flows, constant, symbols, dates):
    spec = protocol()
    expected = {f"{arm}-{s}" for s in spec["seeds"] for arm in spec["arms"]}
    if set(cells) != expected or set(flows) != expected:
        raise ValueError("all horizon pairs required")

    def assess(seeds):
        def pooled(arm):
            years = [[cells[f"{arm}-{s}"]["yearly"][str(y)] for s in seeds] for y in spec["years"]]
            loss, prior = [np.array([mean(r[key] for r in rows) for rows in years])
                           for key in ("sse", "prior_sse")]
            if prior.sum() <= 0:
                raise ValueError("positive benchmark error required")
            return dict(skill=float(1-loss.sum()/prior.sum()), better_years=int((loss < prior).sum()))

        one, ten = (pooled(a) for a in ("one", "ten"))
        rows = [cells[f"ten-{s}"] for s in seeds]
        diff = np.mean([flows[f"ten-{s}"]-flows[f"one-{s}"] for s in seeds], axis=0)
        sensitivity = concentration(diff, symbols, dates)
        net = mean(v["score"] for v in rows)
        gain = net-mean(cells[f"one-{s}"]["score"] for s in seeds)
        np.testing.assert_allclose(gain*100, sensitivity["total_pp"], atol=1e-8, rtol=0)
        stock, etf = [mean(v["groups"][g]["excess_return"] for v in rows) for g in ("stock", "etf")]
        median = mean(v["groups"]["stock"]["median_excess_return"] for v in rows)
        worse = mean(v["holding_drawdown"]-v["mean_max_drawdown"] for v in rows)
        predictive = ten["skill"] > 0 and ten["better_years"] >= spec["minimum_years"]
        economic = (net > constant["score"] and gain > 0 and sensitivity["excluding_best_date_pp"] > 0
                    and min(stock, etf, median, -worse) >= -spec["tolerance"])
        return dict(passed=predictive and economic, predictive_passed=predictive, economic_passed=economic,
                    one=one, ten=ten, gain_one=gain, gain_constant=net-constant["score"],
                    stock_excess=stock, etf_excess=etf, median_stock_excess=median,
                    drawdown_worsening=worse, sensitivity=sensitivity)

    individual = {str(s): assess([s]) for s in spec["seeds"]}
    average = assess(spec["seeds"])
    count = sum(r["passed"] for r in individual.values())
    return dict(seeds=individual, seed_mean=average, passing_seeds=count,
                passed=average["passed"] and count >= spec["minimum_seeds"])


def evaluate(data, payload, folder):
    spec = protocol()
    if digest(data) != spec["dataset"] or checksum(STUDY / "evaluation.json") != EVALUATION:
        raise ValueError("original daily panel and reference required")
    view = training_window(data, original_panel_only=True)
    episodes = view["episodes"]
    dates = [b["session"] for b in next(iter(episodes.values()))["bars"][1:]]
    if [dates[0], dates[-1]] != spec["period"]:
        raise ValueError("fixed horizon window required")
    symbols = [e["symbol"] for e in episodes.values()]
    stocks = set(symbols) - set(UNIVERSE)
    stock_keys = {k for k, e in episodes.items() if e["symbol"] in stocks}
    tables, yearly, sizes = {}, {}, {}
    for key, meta, _, (xp, actual), _ in folds(payload):
        record = json.loads((folder / (key + ".json")).read_bytes())
        pred, decisions = check_horizons(record, meta, xp)
        year = str(meta["year"])
        ids = [r[:3] for r in payload["rows"] if r[2][:4] == year]
        if digest(ids) != meta["keys_sha256"]:
            raise ValueError("horizon fold identity changed")
        sizes[year] = {k: meta[k] for k in ("training_rows", "probe_rows", "scored_rows")}
        for i, arm in enumerate(spec["arms"]):
            name = f"{arm}-{meta['seed']}"
            columns = slice(2*i, 2*i+2)
            table = tables.setdefault(name, {})
            for identity, row in zip(ids, decisions[:, i].tolist(), strict=True):
                if tuple(identity) in table:
                    raise ValueError("duplicate horizon forecast")
                table[tuple(identity)] = row
            yearly.setdefault(name, {})[year] = errors(
                ids, pred[:, columns], actual[:, columns], np.asarray(meta["prior"])[columns], stock_keys)
    constant = replay(view, stocks, {})
    ref = json.loads((STUDY / "evaluation.json").read_bytes())
    if constant["paths_sha256"] != ref["constant_long"]["paths_sha256"]:
        raise ValueError("always-long paths changed")
    cells, flows = {}, {}
    for name, table in tables.items():
        cells[name], flows[name] = replay_cell(view, table, yearly[name], stocks, dates)
    return dict(cells=cells, constant_long=constant, holding_sha256=HOLDING, sizes=sizes,
                gates=gate(cells, flows, constant, symbols, dates), development_evaluated=False,
                retired_test_access=False, performance_promotion=False)
