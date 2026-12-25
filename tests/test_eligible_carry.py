from dataclasses import replace

import numpy as np
import pytest
from test_core import bar

from rl_stocks.models.carry import predict, summarize
from rl_stocks.training.supervised.carry_data import components, outcome, samples, split
from rl_stocks.training.supervised.carry_runner import check_record, run


def test_next_open_gap_excludes_unowned_dividends_and_charges_borrow():
    previous, entry, exit_bar = bar(), bar("2020-01-03"), bar("2020-01-06")
    y = outcome(previous, entry, exit_bar, 2.)
    assert y[2] == pytest.approx(-999 * 100 * .03 / 252 / 100000)
    assert y[3] == pytest.approx(0)
    np.testing.assert_allclose(y, outcome(previous, replace(entry, dividend=1), exit_bar, 2.))
    paid = outcome(previous, entry, replace(exit_bar, dividend=1), 2.)
    assert paid[3] == pytest.approx(.00999)
    assert paid[2] - y[2] == pytest.approx(-.00999)
    np.testing.assert_allclose(y, outcome(previous, entry, replace(exit_bar, split=2, open=50), 2.))
    np.testing.assert_allclose(y, outcome(previous, entry, replace(exit_bar, high=150, low=50, close=140), 2.))
    with pytest.raises(ValueError):
        outcome(previous, entry, bar("2021-01-04"), 2.)


def test_stopped_inventory_has_no_incremental_overnight_outcome():
    y = outcome(bar(), bar("2020-01-03", high=111, low=89), bar("2020-01-06", op=110), 2.)
    assert y[0] < 0 and y[1] < 0 and y[2:] == [0., 0.]


def test_separated_history_stops_at_decision_and_requires_causal_dates():
    bars = [bar(f"2020-01-{i:02}") for i in range(1, 23)]
    bars[20] = replace(bars[20], open=50., close=55., split=2., dividend=1.)
    x = components(bars, 20)
    np.testing.assert_allclose(x, [.02, .1, .004, .02, .001, .005])
    bars[21] = replace(bars[21], open=900.)
    assert components(bars, 20) == x
    bars[18] = replace(bars[18], available_time=bars[21].available_time)
    with pytest.raises(ValueError):
        components(bars, 20)


def test_fold_purges_equal_release_and_keeps_terminal_unlabelled_request():
    def row(a, b, c, value):
        return ["A", a + "T21:15:00Z", b + "T21:15:00Z", c + "T21:15:00Z" if c else None,
                [value]*19, [value]*4 if c else None]
    rows = [row("2017-12-26", "2017-12-27", "2017-12-28", 1.),
            row("2017-12-27", "2017-12-28", "2017-12-29", 2.),
            row("2017-12-29", "2018-01-02", "2018-01-03", 3.),
            row("2018-01-02", "2018-01-03", None, 4.)]
    (x, y), (xp, yp), _, norm = split(rows, 2018, "daily")
    assert len(x) == len(y) == len(yp) == 1 and xp.shape == (2, 7)
    assert norm["means"] == (1.,)*7


def test_circular_bootstrap_preserves_panel_order_and_date_blocks():
    ids = samples(60, 11, 3, 4, size=3)
    assert np.all(np.diff(ids.reshape(3, -1, 3), axis=2) == 1)
    assert np.all(np.diff(ids[:, ::3].reshape(3, -1, 4), axis=2) % 60 == 3)
    np.testing.assert_array_equal(ids, samples(60, 11, 3, 4, size=3))
    with pytest.raises(ValueError):
        samples(61, 11, 3, 4, size=3)


def test_switching_accounts_for_paired_dispersion_and_margin():
    weights = np.zeros((16, 4, 8))
    x = np.zeros((2, 7))
    weights[:, 0, 0] = .0005
    f, directions = summarize(predict(weights, x))
    assert directions.tolist() == [[-1, 0, 1]] * 2
    record = dict(weights=weights.tolist(), metadata={}, forecast=f.tolist(), decisions=directions.tolist())
    check_record(record, {}, x)
    record["decisions"][0][0] = 1
    with pytest.raises(AssertionError):
        check_record(record, {}, x)
    weights[:, 0, 0] = .001
    assert (summarize(predict(weights, x))[1] == -1).all()
    weights[:8, 0, 0] = -.001
    assert summarize(predict(weights, x))[1].tolist() == [[-1, 0, 1]] * 2
    with pytest.raises(ValueError):
        predict(weights, np.ones((1, 6)))


def test_carry_stays_colab_only(tmp_path):
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path)


def test_carry_requests_keep_previous_side_and_isolate_symbols():
    from rl_stocks.evaluation.carry import requests

    bars = [dict(available_time=t) for t in ["2018-12-28", "2018-12-31", "2019-01-02"]]
    episodes = {s: dict(bars=bars) for s in ("A", "B")}
    table = {(s, a["available_time"], b["available_time"]): [-1, 0, 1]
             for s in episodes for a, b in zip(bars, bars[1:])}
    table["A", "2018-12-28", "2018-12-31"] = [-1, -1, -1]
    assert list(requests(episodes, table).values()) == [-1, -1, 1, 1]
    with pytest.raises(ValueError):
        requests(episodes, {**table, ("C", "x", "y"): [0, 0, 0]})


def test_carry_gate_checks_overnight_and_full_targets_independently():
    from rl_stocks.evaluation.carry import gate, score

    actual = np.array([[1., 2., 3., 4.]])
    scored = score(np.array([[1., 1., 0., 0.], [99.]*4]), actual, np.zeros(4))
    assert scored["rows"] == 1 and scored["full_sse"] == 1 and scored["overnight_sse"] == 25
    cells = {}
    for seed in (11, 23, 37):
        for arm in ("separated", "daily"):
            err = 98 if arm == "separated" else 100
            yearly = {str(y): dict(prior_full_sse=100, prior_overnight_sse=100,
                                   overnight_sse=err, full_sse=err) for y in (2018, 2019, 2020)}
            cells[f"{arm}-{seed}"] = dict(yearly=yearly, score=1/err,
                                           groups={"stock": dict(excess_return=0, median_excess_return=0),
                                                   "etf": dict(excess_return=0)},
                                           mean_max_drawdown=-.3, holding_drawdown=-.3)
    assert gate(cells, dict(score=0))["passed"]
    cells["separated-11"]["yearly"]["2018"]["full_sse"] = 106
    assert gate(cells, dict(score=0))["passing_seeds"] == 2
    cells["separated-23"]["yearly"]["2019"]["overnight_sse"] = 102
    assert not gate(cells, dict(score=0))["passed"]
