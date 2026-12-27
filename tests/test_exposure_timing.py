from dataclasses import asdict
from datetime import date, timedelta

import pytest
from test_core import bar

from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.evaluation.exposure_timing import attribute, flat_reason, partition


def test_level_and_timing_add_to_active_pnl():
    assert partition([.5, .5], [5, 3]) == (.5, -4., 0.)
    assert partition([0, 2], [5, 3]) == (1., 0., -2.)
    assert partition([-1, 0, 1], [1, 0, 4]) == (0., -5., 3.)
    for shares, gains in [([], []), ([1], [1, 2]), ([float("nan")], [1])]:
        with pytest.raises(ValueError):
            partition(shares, gains)


def test_last_fill_classifies_flat_night_including_partial_target():
    row = dict(quantity=0, raw_action=[1, 1, 1, 1])
    assert flat_reason(row, []) == "unfilled"
    partial = [dict(reason="target_near")]
    assert flat_reason(row, partial) == "target"
    assert flat_reason(row, partial + [dict(reason="holding_limit")]) == "holding_limit"
    assert flat_reason(dict(row, raw_action=[0]*4), [dict(reason="close")]) == "cash"
    with pytest.raises(ValueError):
        flat_reason(dict(row, quantity=1), partial)


def test_complete_replay_with_split_dividend_stop_gap_partial_and_short():
    days = ["2017-12-29"] + [str(date(2018, 1, 2)+timedelta(days=i)) for i in range(735)] + ["2020-12-02"]
    bars = [bar(day, 50, 51, 49, 50) for day in days]
    bars[:6] = [bar(days[0]), bar(days[1], 100, 109, 99, 101),
                bar(days[2], 100, 101, 94, 100), bar(days[3], 102, 103, 99, 100),
                bar(days[4], 50, 51, 49, 50, split=2, dividend=.1), bar(days[5], 50, 51, 49, 50)]
    e = dict(symbol="SPY", split="train", bars=[asdict(b) for b in bars], atr=[1.]*len(days))
    requests = {("k", b.available_time, c.available_time): (-1 if i == 4 else 1)
                for i, (b, c) in enumerate(zip(bars, bars[1:]))}
    run = account("k", e, requests)
    r = attribute(e, run)
    assert r["nights_holding_limit"] > 0
    assert r["nights_stop"] == 1
    assert r["flat_stop"] < 0 and r["exit_target"] > 0
    assert r["borrow"] < 0
    assert r["excess"] == pytest.approx(100*(run["metrics"]["net_return"]
                                            -run["baselines"]["buy_hold"]["metrics"]["net_return"]))
