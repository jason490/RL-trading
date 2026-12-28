from dataclasses import asdict

import pytest
from test_core import bar

from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.evaluation.june_excess import contribution, june, summary


def test_june_reconciles_daily_gains_and_inherited_short():
    bars = [bar("2020-05-28"), bar("2020-05-29")]+[bar(f"2020-06-{i:02}", 98, 99, 96, 97)
                                                   for i in range(1, 23)]
    e = dict(symbol="SPY", bars=[asdict(b) for b in bars], atr=[2.]*len(bars))
    sides = {("k", a.available_time, b.available_time): -1 for a, b in zip(bars, bars[1:])}
    run = account("k", e, sides)
    dates, ids, gains = june(dict(k=run))
    assert dates[ids[0]] == "2020-06-01"
    first = contribution(e, run, 1, 2)
    assert first["short"] > 0 and first["long"] == 0 and first["holding"] < 0
    assert first["excess"] == pytest.approx(gains[0])
    assert summary([first]*2)["inherited_short"] == 2
    assert contribution(e, run, 1, 23)["excess"] == pytest.approx(gains.sum())
    with pytest.raises(ValueError):
        june(dict(k=dict(run, rows=run["rows"][:-1])))
