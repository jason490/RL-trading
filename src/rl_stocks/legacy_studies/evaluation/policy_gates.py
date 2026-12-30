"""Registered paired comparisons on matched dollar paths, reused across seeds."""

from collections import defaultdict
from statistics import mean, median

import numpy as np


def concentration(dates, advantage):
    """Remove the strongest day or calendar month's contribution without refitting."""
    if (len(dates) != len(advantage) or not dates or dates != sorted(set(dates))
            or not np.isfinite(advantage).all() or dates[-1] > "2020-12-02"):
        raise ValueError("matched chronological training-window accounts required")
    by_date = dict(zip(dates, advantage, strict=True))
    months = defaultdict(float)
    for date, value in by_date.items():
        months[date[:7]] += value
    day = max(by_date, key=by_date.get)
    month = max(months, key=months.get)
    total = float(sum(advantage))
    return dict(excess=total, strongest_day=day, strongest_month=month,
                without_day=float(total-by_date[day]), without_month=float(total-months[month]))


def group(dates, summaries, paths, *, etfs, spec):
    """Apply the same rule to one seed or to equally weighted seed averages."""
    symbols = set(summaries[0]["symbols"])
    if any(set(s["symbols"]) != symbols for s in summaries) or not symbols:
        raise ValueError("paired symbol summaries required")
    matrix = np.asarray([[summary["symbols"][s] for s in sorted(symbols)] for summary in summaries])
    if not np.isfinite(matrix).all():
        raise ValueError("finite account measures required")
    excess = matrix[:, :, 0] - matrix[:, :, 1]
    typical = median(excess.mean(axis=0).tolist())
    annual = [s["history"]["annual_mean_returns"] for s in summaries]
    annual_excess = {str(y): mean(a[str(y)][0]-a[str(y)][1] for a in annual) for y in spec["years"]}
    dd = float((matrix[:, :, 3] - matrix[:, :, 2]).mean())
    path = np.asarray([p["policy"] for p in paths])
    if (path.shape != (len(summaries), len(dates)) or any(
            set(p) != {"holding", "long", "roots", "policy"} or
            any(np.shape(values) != (len(dates),) for values in p.values()) for p in paths)):
        raise ValueError("all daily comparator paths required")
    if not np.allclose([sum(p["policy"])-sum(p["holding"]) for p in paths],
                       excess.mean(axis=1), rtol=0, atol=1e-10):
        raise ValueError("account excess and daily contributions disagree")
    comparisons = {"cash": concentration(dates, path.mean(axis=0))}
    for comparator in ("holding", "long", "roots"):
        delta = path - np.asarray([p[comparator] for p in paths])
        comparisons[comparator] = concentration(dates, delta.mean(axis=0))
    limits = dict(drawdown=dd <= spec["tolerance"],
                  years=sum(v > 0 for v in annual_excess.values()) >= spec["minimum_years"])
    if not etfs:
        limits["median_stock"] = typical >= -spec["tolerance"]
    for comparator, values in comparisons.items():
        least = min(values[k] for k in ("excess", "without_day", "without_month"))
        limits[comparator] = least >= -spec["tolerance"] if comparator == "holding" else least > 0
    return dict(passed=all(limits.values()), checks=limits, comparisons=comparisons,
                annual_excess=annual_excess, median_excess=typical, extra_drawdown=dd,
                net=float(matrix[:, :, 0].mean()), holding=float(matrix[:, :, 1].mean()),
                ahead=int((excess.mean(axis=0) > 0).sum()), ahead_all=int((excess > 0).all(axis=0).sum()),
                drawdown=float(matrix[:, :, 2].mean()), short=float(matrix[:, :, 4].mean()))


def gates(dates, results, daily, spec):
    names = {"original", "etfs", "transfer"}
    if (set(results) != set(spec["seeds"]) or set(daily) != set(spec["seeds"])
            or any(set(a) != names for a in [*results.values(), *daily.values()])):
        raise ValueError("complete seeds and panels required")

    def verdict(seeds):
        details = {g: group(dates, [results[s][g]["policy"] for s in seeds],
                            [daily[s][g] for s in seeds], etfs=g == "etfs", spec=spec)
                   for g in sorted(names)}
        return dict(passed=all(v["passed"] for v in details.values()), groups=details)

    individual = {str(s): verdict([s]) for s in spec["seeds"]}
    average = verdict(spec["seeds"])
    count = sum(r["passed"] for r in individual.values())
    return dict(passed=average["passed"] and count >= spec["minimum_seeds"],
                passing_seeds=count, seed_mean=average, individual=individual)
