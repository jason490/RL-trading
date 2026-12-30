"""Matched forward account diagnostics. No inputs for action or checkpoint selection."""

from collections import defaultdict
from statistics import mean, median, stdev

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.evaluation.direction import directional_attribution


def drawdown(equities, initial):
    peak, worst = initial, 0.
    for value in equities:
        peak = max(peak, value)
        worst = min(worst, value/peak-1)
    return 100*worst


def matching_rows(protocol, journal):
    """Reject partial, misaligned or backfilled settlement histories before any averages."""
    accounts = {(a["name"], s): a["bundle_id"] for a in protocol["arms"] for s in protocol["symbols"]}
    pending, history, benchmark = {}, defaultdict(list), defaultdict(list)
    last = ""
    for index, day in enumerate(journal):
        date = day["session"]
        if date <= last or index > protocol["review_sessions"]:
            raise ValueError("invalid forward session order")
        if len(day["settlements"]) != len(pending) or len(day["baselines"]) != (
                len(protocol["symbols"]) if index else 0):
            raise ValueError("incomplete forward settlements")
        for row in day["settlements"]:
            key = (row["arm"], row["symbol"])
            previous = pending.pop(key, None)
            if (not previous or row["session"] != date or previous["execution_session"] != date
                    or previous["recorded_at"] != row["source_decision_recorded_at"]
                    or previous["action"] != row["raw_action"]):
                raise ValueError("unmatched forward settlement")
            history[key].append(row)
        if pending:
            raise ValueError("unsettled matched decision")
        if index and {r["symbol"] for r in day["baselines"]} != set(protocol["symbols"]):
            raise ValueError("unmatched forward baseline")
        for row in day["baselines"]:
            if row["session"] != date:
                raise ValueError("unmatched benchmark date")
            benchmark[row["symbol"]].append(row)
        if len(day["decisions"]) != (0 if index == protocol["review_sessions"] else len(accounts)):
            raise ValueError("incomplete forward decisions")
        for row in day["decisions"]:
            key = (row["arm"], row["symbol"])
            if (key in pending or key not in accounts or row["bundle_id"] != accounts[key]
                    or row["decision_session"] != date or row["execution_session"] <= date
                    or not timestamp(day["observed_at"]) <= timestamp(row["recorded_at"])
                    < timestamp(row["execution_open"])):
                raise ValueError("unmatched forward decision")
            pending[key] = row
        last = date
    return history, benchmark


def account(rows, baseline, initial):
    events = [event for row in rows for event in row["events"]]
    sides = directional_attribution({"bars": [{}, *baseline]}, rows, events, initial)
    net = 100*(rows[-1]["equity"]/initial-1)
    holding = 100*(baseline[-1]["equity"]/initial-1)
    return dict(return_pct=net, holding_pct=holding, excess_pp=net-holding,
                max_drawdown_pct=drawdown([r["equity"] for r in rows], initial),
                holding_drawdown_pct=drawdown([r["equity"] for r in baseline], initial),
                costs=rows[-1]["costs"], holding_costs=baseline[-1]["costs"],
                long_pp=100*sides["long_return_contribution"],
                short_pp=100*sides["short_return_contribution"],
                short_active_sessions=sides["short_active_sessions"])


def group(scores, symbols):
    rows = [scores[s] for s in symbols]
    if not rows:
        return None
    return dict(count=len(rows), return_pct=mean(r["return_pct"] for r in rows),
                holding_pct=mean(r["holding_pct"] for r in rows),
                mean_excess_pp=mean(r["excess_pp"] for r in rows),
                median_excess_pp=median(r["excess_pp"] for r in rows),
                ahead=sum(r["excess_pp"] > 0 for r in rows),
                short_contribution_pp=mean(r["short_pp"] for r in rows),
                mean_costs=mean(r["costs"] for r in rows))


def summarize(protocol, journal):
    rows, benchmark = matching_rows(protocol, journal)
    initial = protocol["simulation"]["initial_equity"]
    held = list(benchmark.values())
    settled = max(0, len(journal)-1)
    due = settled == protocol["review_sessions"]
    base = mean(100*(v[-1]["equity"]/initial-1) for v in held) if held else None
    base_dd = mean(drawdown([r["equity"] for r in v], initial) for v in held) if held else None
    stocks = [s for s in protocol["symbols"] if s not in UNIVERSE]
    etfs = [s for s in protocol["symbols"] if s in UNIVERSE]
    summaries = []
    for arm in protocol["arms"]:
        scores = {s: account(rows[(arm["name"], s)], benchmark[s], initial)
                  for s in protocol["symbols"]} if settled else {}
        declining = [scores[s] for s in stocks if scores[s]["holding_pct"] < 0] if scores else []
        summaries.append(dict(
            arm=arm["name"], family=arm["family"], seed=arm["seed"],
            return_pct=mean(v["return_pct"] for v in scores.values()) if scores else None,
            mean_max_drawdown_pct=mean(v["max_drawdown_pct"] for v in scores.values()) if scores else None,
            mean_costs=mean(v["costs"] for v in scores.values()) if scores else None,
            stocks=group(scores, stocks) if scores else None, etfs=group(scores, etfs) if scores else None,
            declining_stocks_report_only=dict(count=len(declining), profitable_and_short=sum(
                r["return_pct"] > 0 and r["short_pp"] > 0 for r in declining)) if stocks and scores else None,
            by_symbol=scores))
    families = []
    for name in sorted({a["family"] for a in summaries}):
        arms = [r for r in summaries if r["family"] == name]
        returns = [r["return_pct"] for r in arms] if settled else []
        excess = [r-base for r in returns]
        review = protocol["review"]
        passed = (len(arms) >= 3 and mean(excess) > review["minimum_mean_excess_return_pp"]
                  and sum(v > 0 for v in excess) >= review["minimum_positive_seeds"]
                  and base_dd-mean(r["mean_max_drawdown_pct"] for r in arms)
                  <= review["maximum_mean_drawdown_worsening_pp"]) if due else None
        families.append(dict(family=name, mean_return_pct=mean(returns) if returns else None,
                             seed_std_pp=stdev(returns) if len(returns) > 1 else None,
                             mean_excess_return_pp=mean(excess) if excess else None,
                             research_review_passed=passed))
    curves = []
    for day in journal[1:]:
        for arm in protocol["arms"]:
            subset = [r for r in day["settlements"] if r["arm"] == arm["name"]]
            curves.append(dict(arm=arm["name"], session=day["session"],
                               return_pct=mean(100*(r["equity"]/initial-1) for r in subset)))
    return dict(settled_sessions=settled, review_due=due, buy_hold_return_pct=base,
                buy_hold_mean_max_drawdown_pct=base_dd, cash_return_pct=0. if settled else None,
                arms=summaries, families=families, curves=curves,
                decisions_recorded=sum(len(day["decisions"]) for day in journal))
