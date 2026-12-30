"""Matched account and concentration diagnostics remain strictly descriptive."""

import numpy as np
import pytest

from rl_stocks.evaluation.sector_breadth import omitted, sensitivity, summarize
from rl_stocks.evaluation.sector_diagnostics import execution, protocol, returns


def test_locked_universe_and_full_policy_roster():
    spec = protocol()
    assert len(spec["arms"]) == 5 and spec["seeds"] == [11, 23, 37]
    assert spec["period"][-1] == "2020-12-02"


def test_exclusion_removes_whole_sector_and_reweights_remaining_names():
    gains = dict(A=10., B=4., C=-5.)
    assert omitted(gains, dict(A="x", B="x", C="y")) == {"x": -5., "y": 7.}
    assert omitted(gains, {s: s for s in gains})["A"] == -.5
    for groups in [dict(A="x", B="x"), dict(A="x", B="x", C="x")]:
        with pytest.raises(ValueError):
            omitted(gains, groups)


DATES = ["2018-01-02", "2019-06-05", "2020-06-11", "2020-06-12", "2020-11-13"]


def test_one_day_contribution_differs_from_whole_month():
    s = sensitivity(DATES, [1., -4., 18., -5., 3.])
    assert s["without_june_11"] == -5.
    assert s["without_june"] == 0. and s["strongest_month"] == "2020-06"
    assert s["without_best_day"] == -5. and s["before_2020"] == -3.
    with pytest.raises(ValueError):
        sensitivity(DATES[::-1], np.ones(len(DATES)))


def fake_run():
    rows = [dict(session=d, equity=e, raw_action=[-1, 1., 1., 1.], quantity=-1 if i > 0 else 1,
                 rejected=None if i else "gap_invalid_geometry", borrow_cost=.1)
            for i, (d, e) in enumerate(zip(DATES, [98000., 99000., 115000., 113000., 108000.]))]
    hold = [dict(session=d, equity=100000.) for d in DATES]
    return dict(rows=rows, events=[dict(reason="reverse_close", impact=2., fee=1.)],
                metrics=dict(net_return=.08, max_drawdown=-.05, costs=3.5, turnover=.1),
                directional=dict(short_return_contribution=.09, long_return_contribution=-.01),
                baselines=dict(buy_hold=dict(rows=hold, metrics=dict(net_return=0., max_drawdown=0.))))


def test_cost_inventory_and_yearly_contributions_reconcile():
    run = fake_run()
    row, increments = returns(run, DATES)
    assert row["annual"]["2020"][0] == pytest.approx(100*(108/99-1))
    assert row["execution"]["short_request_long_close"] == 1
    assert row["execution"]["short_closes"] == 4 and row["execution"]["reversals"] == 1
    summary = summarize({"a": [row]*3}, {"a": increments}, DATES)
    assert summary["ahead_all"] == 1 and summary["excess"] == pytest.approx(8.)
    with pytest.raises(ValueError, match="three seeds"):
        summarize({"a": [row]*2}, {"a": increments}, DATES)
    run["events"][0]["fee"] += 1.
    with pytest.raises(ValueError, match="costs"):
        execution(run)


def test_wrong_baseline_dates_or_later_prices_are_rejected():
    run = fake_run()
    run["baselines"]["buy_hold"]["rows"][-1]["session"] = "2021-01-01"
    with pytest.raises(ValueError, match="calendar"):
        returns(run, DATES)
    later = DATES[:-1] + ["2021-01-01"]
    run["rows"][-1]["session"] = later[-1]
    with pytest.raises(ValueError, match="calendar"):
        returns(run, later)


def test_swaps_change_only_the_named_unscaled_blocks_and_preserve_ranks():
    from rl_stocks.evaluation.sector_probe import swap
    data = np.arange(176.).reshape(2, 88)
    new = swap(data, 0, 1)
    np.testing.assert_array_equal(new[:, :33], data[:, :33])
    np.testing.assert_array_equal(new[:, 33:38], data[:, 38:43])
    np.testing.assert_array_equal(new[:, 43:], data[:, 43:])
    np.testing.assert_array_equal(swap(new, 0, 1), data)
    with pytest.raises(ValueError):
        swap(data, 1, 1)


def test_sign_change_is_distinct_from_strength_and_nonadditive_effect():
    from rl_stocks.evaluation.sector_probe import compare
    base = np.array([[.3, 0., 0., 0.], [-.2, 0., 0., 0.]])
    changed = base.copy()
    changed[:, 0] = [-.7, -.6]
    # An additive shift of +0.05 to both the reference and the swapped prediction.
    results = compare(base, changed, base+.05, changed+.05)
    assert results["sign_flips"] == 1 and results["movement_over_10pp"] == 2
    assert results["mean_shift_pp"] == pytest.approx(70.)
    assert results["nonadditive_shift_pp"] == pytest.approx(0.)
    assert compare(base, changed, base, base)["nonadditive_shift_pp"] == pytest.approx(70.)
    with pytest.raises(ValueError, match="paired bounded"):
        compare(base, changed, changed, np.full_like(base, 1.01))


def test_sector_probe_uses_only_complete_synchronous_training_inputs():
    from rl_stocks.evaluation.sector_probe import NAMES, train_inputs
    dates = ["2018-12-31", "2019-01-02", "2020-12-02", "2020-12-03"]
    ready = [0.]*33 + [1., .1, .2, .3, .5]*11
    missing = ready.copy()
    missing[33] = 0.
    e = dict(symbol="SPY", split="train", bars=[dict(session=d, symbol="SPY") for d in dates],
             features=[[], missing, ready, []])
    contract = dict(issuer_labels_in_observation=False, benchmark="SPY")
    data = dict(names=["price"]*33+NAMES, manifest=dict(universe=["SPY"], sector_rotation=contract),
                episodes=dict(one=e, future=dict(split="test")))
    x, summary = train_inputs(data)
    assert x.shape == (1, 88) and summary["start"] == "2020-12-02"
    assert summary["omitted_dates"] == 1
    e["features"][2][33] = .7
    with pytest.raises(ValueError, match="availability mask"):
        train_inputs(data)


def test_frozen_scorecard_matches_csv_and_balances_panel_membership():
    import csv
    from io import StringIO
    import json
    from rl_stocks.reporting.sector_explorer import csv_table, page
    from rl_stocks.evaluation.sector_diagnostics import OUTPUT, PROTOCOL

    report = json.loads((OUTPUT/"breadth.json").read_bytes())
    assert report["protocol"] == PROTOCOL
    assert not report["training_performed"] and not report["retired_test_access"]
    table = csv_table(report)
    assert table == (OUTPUT/"symbols.csv").read_text()
    names = list(csv.DictReader(StringIO(table)))
    assert len(names) == len({r["symbol"] for r in names}) == 111
    assert next(r for r in names if r["symbol"] == "QQQ")["best_net"] == "holding"
    assert next(r for r in names if r["symbol"] == "D")["best_net"] == "cash-daily / directional-daily"
    html = page(report)
    assert "__AUDIT__" not in html and "https://" not in html
    assert "assetTable" in html and "without_june" in html
    for p, count in [("original", 22), ("transfer", 85), ("etfs", 4)]:
        subset = [r for r in names if r["group"] == p]
        assert len(subset) == count
        for arm in report["arms"]:
            actual = np.mean([float(r[arm+"_pct"]) for r in subset])
            assert actual == pytest.approx(report["summary"][p][arm]["net"], abs=1e-6)


def test_frozen_probe_uses_all_pairs_and_preserves_normalizers():
    import json
    from rl_stocks.evaluation.sector_diagnostics import OUTPUT, PROTOCOL

    value = json.loads((OUTPUT/"probe.json").read_bytes())
    assert value["protocol"] == PROTOCOL and not value["simulated_returns"]
    assert set(value["cells"]) == {"11", "23", "37"}
    assert value["coverage"]["end"] <= "2020-12-02"
    for cell in value["cells"].values():
        assert cell["unchanged_control"] and len(cell["pairs"]) == 55
        for pair, row in cell["pairs"].items():
            assert len(set(pair.split("-") + row["paired_with"].split("-"))) == 4
            assert 0 <= row["sign_flips"] <= value["coverage"]["rows"]
