from dataclasses import asdict
from datetime import date, timedelta

import pytest
from test_core import bar

from rl_stocks.evaluation.direction_classifiers import account
from rl_stocks.evaluation.drawdown_windows import attribute, common_month, summarize, worst


def test_first_trough_latest_peak_including_initial():
    assert worst([100, 50, 100, 50]) == (0, 1, -.5)
    assert worst([100, 120, 120, 60]) == (2, 3, -.5)
    assert worst([100, 120]) == (0, 0, 0.)
    for x in ([100], [100, float("nan")], [0, 1]):
        with pytest.raises(ValueError):
            worst(x)


def test_concentration_needs_same_month_and_majority_on_each_panel():
    def panel(*days):
        return summarize([dict(peak="a", trough=d, sessions=int(d != "none")) for d in days])

    first = panel("2019-01-01", "2019-01-05", "2019-03-01")
    for other in (panel("2019-03-01"), panel("2019-01-01", "none"), panel("none")):
        assert not common_month(dict(stocks=first, transfer=other))
    assert common_month(dict(stocks=first, transfer=first)) == ["2019-01"]


def test_peak_to_trough_reversal_and_matched_intervals():
    days = ["2017-12-29"] + [str(date(2018, 1, 2)+timedelta(days=i)) for i in range(728)]
    days += ["2019-12-31", "2020-01-02", "2020-01-03", "2020-01-06",
             "2020-01-07", "2020-01-08", "2020-01-09", "2020-12-02"]
    bars = [bar(day) for day in days]
    bars[-6:] = [bar(days[-6], 100, 105, 100, 104), bar(days[-5], 103, 104, 101, 102),
                 bar(days[-4], 51, 52, 50, 52, split=2, dividend=.1),
                 bar(days[-3], 53, 54, 51, 53), bar(days[-2], 53, 54, 52, 53),
                 bar(days[-1], 60, 61, 58, 60)]
    ep = dict(symbol="SPY", split="train", bars=[asdict(b) for b in bars], atr=[2.]*len(days))
    req = {("k", b.available_time, c.available_time): side for b, c, side in
           zip(bars[:-1], bars[1:], [0]*730+[1, 1, -1, -1, 0, 0], strict=True)}
    run = account("k", ep, req)
    result = attribute(ep, run)
    assert result["peak"] == days[-6] and result["trough"] == days[-2]
    assert result["long"] < 0 and result["short"] < 0
    assert result["dividends"] > 0 and result["costs"] < 0
    assert result["holding_interval"] > 0 > result["holding_drawdown"]
    assert result["drawdown"] == pytest.approx(100*run["metrics"]["max_drawdown"])
    assert result["in2020_excess"]+result["pre2020_excess"] == pytest.approx(
        100*(run["metrics"]["net_return"]-run["baselines"]["buy_hold"]["metrics"]["net_return"]))
    run["metrics"]["max_drawdown"] = 0
    with pytest.raises(ValueError, match="unreconciled"):
        attribute(ep, run)
