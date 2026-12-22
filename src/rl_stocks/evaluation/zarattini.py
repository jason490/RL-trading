"""Fixed training-era comparison of non-RL models on the original daily panel."""

from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from rl_stocks.core.contracts import Bar, digest
from rl_stocks.data.providers.alpaca.intraday import START, END
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.evaluation.direction import declining_stock_summary, directional_attribution
from rl_stocks.evaluation.metrics import metrics
from rl_stocks.evaluation.runner import baselines
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.features.market.zarattini_beat_the_market import (
    STEP, daily_inputs, zarattini_beat_the_market,
)
from rl_stocks.models.momentum import TimeSeriesMomentum
from rl_stocks.models.regime.gaussian import GaussianRegime
from rl_stocks.reporting.initialization import group_metrics

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "b6d48feff3fbc7c1c5e655175524670c5bc908b11541110fa0ca6d69cc89d2f0"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/zarattini_regime.json").read_text())
    if digest(spec) != PROTOCOL:
        raise ValueError("fixed Zarattini diagnostic protocol required")
    return spec


def context(chunks):
    import exchange_calendars as xc
    if digest([digest(c["bars"]) for c in chunks]) != protocol()["spy_sip_chunks_sha256"]:
        raise ValueError("SPY source revision changed")
    calendar = xc.get_calendar("XNYS", start=str(START), end=str(END))
    sessions = [(calendar.session_open(day).to_pydatetime(),
                 calendar.session_close(day).to_pydatetime())
                for day in calendar.sessions if START <= day.date() < END]
    bars = [b for chunk in chunks for b in chunk["bars"]]
    stamps = {timestamp(b["timestamp"]) for b in bars}
    expected = {start + i * STEP for start, end in sessions for i in range((end - start) // STEP)}
    points = list(zarattini_beat_the_market(sessions, bars))
    ny = ZoneInfo("America/New_York")
    daily = {p.session: p for p in points
             if timestamp(p.event_time).astimezone(ny).strftime("%H:%M") == "15:30"}
    return daily, dict(sessions=len(sessions), total_bars=len(bars),
                       regular_bars=len(expected & stamps), checkpoints=len(points),
                       missing_regular_bars=sorted(d.isoformat() for d in expected - stamps),
                       daily_points=len(daily), chunks_sha256=digest([digest(c) for c in chunks]),
                       checkpoints_sha256=digest([asdict(p) for p in points]))


def replay(arm, source, episode, daily):
    """Consume raw observations in sequence. All models begin with flat accounts."""
    if arm not in ("momentum_252", "gaussian", "gaussian_zarattini"):
        raise ValueError("unknown model")
    if source["split"] != "train" or episode["split"] != "train":
        raise ValueError("training-only diagnostic")
    bars = episode["bars"]
    start = next(i for i, b in enumerate(source["bars"]) if b == bars[0])
    if start < 252 or source["bars"][start:] != bars or bars[-1]["session"] > "2020-12-02":
        raise ValueError("complete prior observations and exact train window required")
    model = TimeSeriesMomentum() if arm == "momentum_252" else GaussianRegime()
    sim = Simulator()
    rows = []
    for i in range(start - 252, len(source["bars"]) - 1):
        bar = source["bars"][i]
        move, vol = source["features"][i][:2]
        if arm == "momentum_252":
            if bar["adjustments"] != "split_adjusted_with_dividends" or bar["split"] != 1:
                raise ValueError("split-adjusted price endpoints required")
            model.update(bar["close"])
        else:
            context_row = daily_inputs(daily, bar["session"], bar["available_time"],
                                       masked=arm == "gaussian")
            model.update(move, vol, context_row[1])
        if i < start:
            continue
        action = model.action()
        following = Bar(**source["bars"][i + 1])
        row = sim.advance(action, Bar(**bar), following, source["atr"][i])
        row["session"] = following.session
        rows.append(row)
        if row["equity"] <= 0:
            raise ValueError("bankruptcy stops comparison")
    events = sim.portfolio.events
    return dict(symbol=episode["symbol"], metrics=metrics(rows, events),
                directional=directional_attribution(episode, rows, events),
                baselines=baselines(episode, sim.config), rows=rows, events=events)


def annual_returns(rows):
    previous = 100000.
    ends = {}
    for row in rows:
        ends[row["session"][:4]] = row["equity"]
    result = {}
    for year, value in ends.items():
        result[year] = value / previous - 1
        previous = value
    return result


def summarize(results, stocks):
    if digest({k: r["baselines"]["buy_hold"] for k, r in results.items()}) != protocol()["holding_path_sha256"]:
        raise ValueError("holding paths differ from accepted reference")
    out = group_metrics(results, stocks)
    groups = out["groups"]
    rows = list(results.values())
    drawdown = mean(r["baselines"]["buy_hold"]["metrics"]["max_drawdown"] for r in rows)
    out["comparable"] = (min(g["excess_return"] for g in groups.values()) >= -.02
                         and groups["stock"]["median_excess_return"] >= -.02
                         and drawdown - out["mean_max_drawdown"] <= .02)
    for key in ("turnover", "costs", "sharpe", "volatility"):
        out["mean_" + key] = mean(r["metrics"][key] for r in rows)
    out["decliners"] = declining_stock_summary(results, stocks)
    for name, panel in (("annual", [r["rows"] for r in rows]),
                        ("holding_annual", [r["baselines"]["buy_hold"]["rows"] for r in rows])):
        values = [annual_returns(path) for path in panel]
        out[name] = {year: mean(v[year] for v in values) for year in ("2018", "2019", "2020")}
    out["paths_sha256"] = digest(results)
    return out


def compare(data, daily, output):
    from rl_stocks.core.contracts import canonical
    from rl_stocks.core.files import write_once

    spec = protocol()
    if digest(data) != spec["dataset"] or data["names"][:2] != ["return_1", "volatility_20"]:
        raise ValueError("fixed original training source required")
    view = training_window(data, original_panel_only=True)
    stocks = set(data["manifest"]["evaluation_symbols"]) - {"SPY", "QQQ", "IWM", "DIA"}
    arms = {}
    for arm in spec["arms"]:
        runs = {k: replay(arm, data["episodes"][k], e, daily) for k, e in view["episodes"].items()}
        arms[arm] = summarize(runs, stocks)
        for k, run in runs.items():
            write_once(output / arm / (k + ".json"), canonical(run))
    base, candidate = arms["gaussian"], arms["gaussian_zarattini"]
    gain = candidate["score"] - base["score"]
    positive = sum(v > base["annual"][year] for year, v in candidate["annual"].items())
    spy = view["episodes"]["SPY-train-0"]["bars"][:-1]
    ready = [daily_inputs(daily, b["session"], b["available_time"]) for b in spy]
    return dict(arms=arms, indicator_gain_pp=100 * gain, years_improved=positive,
                indicator_passed=candidate["comparable"] and gain >= .02 and positive >= 2,
                simulation=asdict(SimulationConfig()), sessions=len(spy),
                ready=sum(int(v[0]) for v in ready),
                signals={str(s): sum(1 for v in ready if v[0] and v[1] == s) for s in (-1, 0, 1)})
