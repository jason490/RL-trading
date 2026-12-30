"""Do other sectors add information beyond the target ETF and the market?"""

import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.features.sectors.lagged import WIDTH
from rl_stocks.runtime.colab.sector_leads import verify
from rl_stocks.training.supervised import sector_leads_spec as study
from rl_stocks.training.supervised.carry_data import samples
from rl_stocks.training.supervised.sector_leads_data import calendar, folds
from rl_stocks.training.supervised.sector_leads_runner import check_record

REFERENCES = ("own", "prior", "zero")


def omission(delta, intervals):
    """Remove each day or month touching entry or exit, counting each row once."""
    daily, monthly = {}, {}
    for (entry, after), d in zip(intervals, delta, strict=True):
        if not "2018-01-02" <= entry < after <= "2020-12-02":
            raise ValueError("eligible forward opens required")
        for day in (entry, after):
            daily[day] = daily.get(day, 0.) + float(d)
        for month in dict.fromkeys((entry[:7], after[:7])):
            monthly[month] = monthly.get(month, 0.) + float(d)
    day, month = max(daily, key=daily.get), max(monthly, key=monthly.get)
    total = float(np.sum(delta))
    return dict(day=day, excluding_day=total-daily[day], month=month, excluding_month=total-monthly[month])


def reduction(candidate, reference):
    if reference.sum() <= 0:
        raise ValueError("nonzero reference loss required")
    return float(1-candidate.sum()/reference.sum())


def compare(full, ref, dates, sectors, draws, spec, *, primary=True):
    """Take mean paired seed losses before all summaries in the aggregate comparison."""
    if (full.shape != (len(dates), len(sectors)) or full.shape != ref.shape
            or np.any(full < 0) or np.any(ref < 0)
            or not np.isfinite([full, ref]).all() or not dates or dates != sorted(set(dates))):
        raise ValueError("aligned nonnegative losses required")
    gains = (ref-full).mean(axis=1)
    omitted = omission(gains, dates)
    years = np.array([int(d[0][:4]) for d in dates])
    expected = spec["years"] if primary else [2020]
    if sorted(set(years)) != expected:
        raise ValueError("incomplete execution years")
    annual = {str(y): reduction(full[years == y], ref[years == y]) for y in expected}
    per_target = {name: reduction(full[:, i], ref[:, i]) for i, name in enumerate(sectors)}
    if draws.shape[1] != len(dates):
        raise ValueError("date bootstrap required")
    base = ref.mean(axis=1)
    spread = np.quantile(gains[draws].sum(axis=1)/base[draws].sum(axis=1), [.05, .5, .95])
    curve = {}
    for i, (entry, _) in enumerate(dates):
        curve[entry[:7]] = float(gains[:i+1].sum()*1e8)
    skill = reduction(full, ref)
    checks = dict(pooled=skill >= spec["minimum_skill"],
                  years=sum(v > 0 for v in annual.values()) >= spec["minimum_years"],
                  sectors=sum(v > 0 for v in per_target.values()) >= spec["minimum_sectors"],
                  day=omitted["excluding_day"] > 0, month=omitted["excluding_month"] > 0,
                  lower_percentile=float(spread[0]) > 0)
    return dict(skill=skill, bootstrap_q05_q50_q95=spread.tolist(), omission=omitted,
                annual_skill=annual, sector_skill=per_target, monthly_cumulative_gain_bp2=curve,
                checks=checks if primary else None, passed=all(checks.values()) if primary else None)


def ranks(y, scores):
    """Mean date-wise cross-sectional Spearman correlation, omitting constant ranks."""
    from scipy.stats import rankdata

    ranks = []
    for x in (y, scores):
        r = rankdata(x, axis=1)
        ranks.append(r-r.mean(axis=1, keepdims=True))
    a, b = ranks
    scale = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
    ok = scale > 0
    return dict(mean=float(((a*b).sum(axis=1)[ok]/scale[ok]).mean()) if ok.any() else None,
                valid=int(ok.sum()))


def sensitivity(x, predictions, y, weights, names):
    """Replace one other ETF's block with its fitted mean, retaining all coefficients."""
    w = np.asarray(weights).mean(axis=0)[:, 1:]
    result = {}
    for k, source in enumerate(names):
        cols = slice((k+1)*WIDTH, (k+2)*WIDTH)
        effect = x[:, cols] @ w[:, cols].T
        for j, target in enumerate(names):
            if j == k:
                continue
            surprise = predictions[:, j]-y[:, j]
            change = (surprise-effect[:, j])**2-surprise**2
            result[f"{source}>{target}"] = dict(mean_abs_change_bp=float(np.mean(np.abs(effect[:, j]))*1e4),
                                              mse_gain_bp2=float(change.mean()*1e8))
    return result


def assess(records, spec, panel):
    primary = panel == "main"
    years = spec["years"] if primary else [2020]
    seeds = spec["seeds"]
    symbols = spec[panel]
    if set(records) != {(year, seed) for year in years for seed in seeds}:
        raise ValueError("complete paired sector forecasts required")
    dates = [d for year in years for d in records[year, seeds[0]]["dates"]]
    for year in years:
        anchor = records[year, seeds[0]]
        for seed in seeds[1:]:
            cell = records[year, seed]
            if cell["dates"] != anchor["dates"] or not np.array_equal(anchor["y"], cell["y"]):
                raise ValueError("matched observations required")
    draws = samples(len(dates), spec["uncertainty_seed"], spec["uncertainty_replicates"],
                    spec["block"], size=1)
    by_seed, per_seed = {}, {}
    for seed in seeds:
        batch = [records[y, seed] for y in years]
        losses = {a: np.concatenate([(c["predictions"][a]-c["y"])**2 for c in batch])
                  for a in ("full", *REFERENCES)}
        by_seed[str(seed)] = losses
    by_seed["mean"] = {a: np.mean([d[a] for d in by_seed.values()], axis=0)
                       for a in ("full", *REFERENCES)}
    for tag, values in by_seed.items():
        checks = {a: compare(values["full"], values[a], dates, symbols, draws, spec, primary=primary)
                  for a in REFERENCES}
        per_seed[tag] = dict(comparisons=checks, rmse_bp={a: float(np.sqrt(v.mean())*1e4)
                                                       for a, v in values.items()},
                            passed=all(item["passed"] for item in checks.values()) if primary else None)
    count = sum(bool(per_seed[str(s)]["passed"]) for s in seeds)
    return dict(dates=len(dates), outcomes=len(dates)*len(symbols), results=per_seed,
                passing_seeds=count if primary else None,
                passed=per_seed["mean"]["passed"] and count >= spec["minimum_seeds"] if primary else None)


def evaluate(data, payload, folder):
    spec = study.protocol()
    eligible = set(calendar(data, spec))
    records = {"main": {}, "extended": {}}
    diagnostics, pairs = {}, {}
    for name, meta, _, (xp, y), _ in folds(payload):
        panel, year = meta["panel"], meta["year"]
        record = json.loads((folder / (name+".json")).read_bytes())
        scores = check_record(record, meta, xp)
        keys = [r[:3] for r in payload["panels"][panel]["rows"] if r[1][:4] == str(year)]
        if (digest(keys) != meta["keys_sha256"] or len(keys) != len(y)
                or any(v[:10] not in eligible for row in keys for v in row)):
            raise ValueError("executable SPY-matched dates required")
        scores.update(prior=np.broadcast_to(meta["prior"], y.shape), zero=np.zeros_like(y))
        records[panel][year, meta["seed"]] = dict(y=y, predictions=scores,
                                                dates=[(r[1], r[2][:10]) for r in keys])
        diagnostics[name] = dict(training_dates=meta["training_dates"], dates=len(y),
                                 rank={k: ranks(y, scores[k]) for k in ("own", "full", "prior")},
                                 rmse_bp={k: float(np.sqrt(np.mean((val-y)**2))*1e4)
                                          for k, val in scores.items()})
        pairs[name] = sensitivity(xp, scores["full"], y, record["weights"]["full"], spec[panel])
    outcome = {panel: assess(batch, spec, panel) for panel, batch in records.items()}
    main = outcome["main"]
    decision = dict(passing_seeds=main["passing_seeds"], passed=main["passed"])
    return dict(gates=decision, passed=decision["passed"], panels=outcome, diagnostics=diagnostics,
                pairs=pairs, snapshot=spec["snapshot"], seeds=spec["seeds"], years=spec["years"],
                trading_evaluated=False, development_evaluated=False, retired_test_access=False,
                performance_promotion=False)


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="sector_leads",
                     description=__doc__)
