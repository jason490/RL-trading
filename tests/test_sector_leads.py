from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.evaluation.sector_leads import assess, omission, ranks, sensitivity
from rl_stocks.features.sectors.lagged import fields, relative
from rl_stocks.runtime.colab.sector_leads import SectorLeadsJob
from rl_stocks.training.supervised import sector_leads_spec as study
from rl_stocks.training.supervised.sector_leads_data import panel_rows, payoff, split, validate
from rl_stocks.training.supervised.sector_leads_runner import check_record, fit_record

NAMES = ["SPY", "XLE", "XLU"]
SPEC = study.protocol()


def panel(n=27):
    def build(symbol, j):
        day = str(date(2017, 12, 8) + timedelta(days=j))
        t = day+"T21:15:00+00:00"
        return Bar(symbol, day, day+"T14:00:00+00:00", day+"T21:00:00+00:00", t, t,
                   "yahoo", "yahoo", "test", 100., 101., 99., 100., 100.)
    return {name: [build(name, i) for i in range(n)] for name in NAMES}


def test_future_price_only_changes_released_targets_and_not_inputs():
    bars = panel()
    before = panel_rows(bars, NAMES)
    bars["XLE"][22] = replace(bars["XLE"][22], open=98., dividend=1.)
    with_dividend = panel_rows(bars, NAMES)
    assert before[0][:4] == with_dividend[0][:4]
    assert with_dividend[0][4] == pytest.approx([-.01, 0.])
    assert with_dividend[0][2] == bars["XLE"][22].available_time
    assert with_dividend[1][3] == before[1][3]
    assert with_dividend[2][3] != before[2][3]


def test_market_return_is_removed_and_synchronization_enforced():
    series = panel()
    for path in series.values():
        path[20] = replace(path[20], open=101.)
    inputs = relative(series, NAMES, 20)
    assert inputs[0] == pytest.approx(.01) and inputs[6:] == [0.]*12
    series["XLE"][19] = replace(series["XLE"][19], available_time="2017-12-28T22:00:00+00:00")
    with pytest.raises(ValueError):
        relative(series, NAMES, 20)
    with pytest.raises(ValueError):
        panel_rows(series, NAMES)
    with pytest.raises(ValueError):
        payoff(series["XLE"][1], series["XLU"][2], series["XLE"][0].available_time)


def test_fold_excludes_labels_coinciding_with_first_decision():
    rows = panel_rows(panel(), NAMES)
    rows[0][3] = [1.]*18
    rows[1][3] = [40.]*18
    rows[2][3] = [50.]*18
    assert rows[2][2] == rows[4][0]
    fit, probe, ids, norm = split(dict(rows=rows, names=NAMES, fields=fields(NAMES)), 2018)
    assert len(fit[0]) == 1 and set(norm["means"]) == {1.}
    assert len(probe[0]) == len(ids) == 2
    assert rows[1][2] == ids[0][0]


def test_frozen_sector_controls_cannot_use_other_columns():
    meta = dict(names=NAMES, probe_dates=2)
    xp = np.zeros((2, 18))
    xp[0, 12] = .02
    own = np.zeros((16, 2, 19))
    full = own.copy()
    full[:, 0, 13] = .5
    record = dict(metadata=meta, weights=dict(own=own, full=full),
                  predictions=dict(own=np.zeros((2, 2)), full=[[.01, 0.], [0., 0.]]))
    scores = check_record(record, meta, xp)
    results = sensitivity(xp, scores["full"], scores["full"], full, NAMES[1:])
    assert results["XLU>XLE"] == pytest.approx(dict(mean_abs_change_bp=50., mse_gain_bp2=5000.))
    assert results["XLE>XLU"]["mse_gain_bp2"] == 0.
    own[:, 0, 13] = .01
    with pytest.raises(ValueError, match="leaked"):
        check_record(record, meta, xp)
    with pytest.raises(ValueError):
        validate(dict(protocol=study.PROTOCOL))
    with pytest.raises(RuntimeError, match="Colab"):
        fit_record(None, None, None, None, None, None)
    assert SectorLeadsJob.configuration()["main"] == sorted(set(SPEC["extended"]) - {"XLRE", "XLC"})


def test_straddling_months_remove_both_endpoints_once():
    dates = [("2018-01-30", "2018-01-31"), ("2018-01-31", "2018-02-01"),
             ("2018-02-01", "2018-02-02"), ("2018-02-02", "2018-02-05")]
    result = omission([2., 5., 3., 1.], dates)
    assert result == dict(day="2018-02-01", excluding_day=3., month="2018-02", excluding_month=2.)
    with pytest.raises(ValueError):
        omission([1.], [("2020-12-01", "2021-01-04")])
    assert ranks(np.array([[1., 2.]]), np.array([[2., 1.]]))["mean"] == pytest.approx(-1.)
    assert ranks(np.ones((1, 2)), np.ones((1, 2))) == dict(mean=None, valid=0)


def records(years, width):
    result = {}
    for year in years:
        dates = [(f"{year}-01-{i:02d}", f"{year}-01-{i+1:02d}") for i in range(2, 25)]
        y = np.ones((len(dates), width))
        for seed in SPEC["seeds"]:
            values = dict(own=y*.1, prior=y*.2, zero=y*0., full=y*.9)
            result[year, seed] = dict(dates=dates, predictions=values, y=y.copy())
    return result


def test_extended_panel_is_never_eligible_and_two_seeds_must_pass():
    extra = assess(records([2020], 11), SPEC, "extended")
    assert extra["passed"] is None and extra["passing_seeds"] is None
    values = records(SPEC["years"], 9)
    for seed in (11, 23):
        for year in SPEC["years"]:
            v = values[year, seed]["predictions"]
            v["own"] = v["full"].copy()
        result = assess(values, SPEC, "main")
        assert result["passed"] == (seed == 11)
    assert result["results"]["mean"]["passed"] and result["passing_seeds"] == 1
    wrong = deepcopy(values)
    wrong[2019, 11]["y"][0, 1] = .1
    with pytest.raises(ValueError):
        assess(wrong, SPEC, "main")


def test_all_sector_outputs_and_no_model_selection():
    from rl_stocks.reporting.sector_leads import OUTPUT, influences, load_report, table

    report = load_report()
    assert not report["passed"] and not report["trading_evaluated"]
    assert table(report) == (OUTPUT / "pairs.csv").read_text()
    for panel, n in (("main", 72), ("extended", 110)):
        rows = list(influences(report, panel))
        assert len(rows) == len({(v["source"], v["target"]) for v in rows}) == n
        assert all(v["source"] != v["target"] and v["helpful_folds"] <= v["folds"] for v in rows)
    checks = report["panels"]["main"]["results"]["mean"]["comparisons"]["own"]
    assert all(v < 0 for v in checks["annual_skill"].values())
    assert sum(v > 0 for v in checks["sector_skill"].values()) == 2
