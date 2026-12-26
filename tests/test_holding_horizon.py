from dataclasses import asdict, replace

import numpy as np
import pytest
from test_core import bar

from rl_stocks.training.supervised.carry_data import outcome, split
from rl_stocks.training.supervised.carry_runner import check_horizons, horizon_summary, run
from rl_stocks.training.supervised.horizon import _labels, payoff, protocol, validate


def test_one_session_target_matches_and_last_open_excludes_later_prices():
    bars = [bar(), bar("2020-01-03"), bar("2020-01-06", op=101, close=101)]
    assert payoff(bars, [2.]) == outcome(*bars, 2.)[:2]
    original = payoff(bars, [2.])
    bars[-1] = replace(bars[-1], close=110, high=112, low=70)
    assert payoff(bars, [2.]) == original
    with pytest.raises(ValueError):
        payoff(bars, [2., 2.])


def test_ten_sessions_account_for_ten_borrows_and_delayed_purge():
    bars = [bar(f"2020-01-{i:02d}") for i in range(1, 13)]
    short, long = payoff(bars, [2.]*10)
    assert long == pytest.approx(-59.94/100000)
    assert short < long - 9 * 99900*.03/252/100000
    episode = dict(bars=list(map(asdict, bars)), split="train", atr=[2.]*12)
    ids = [(a.available_time, b.available_time) for a, b in zip(bars, bars[1:])]
    labels = _labels(("X", episode, ids, 10))
    assert len(labels) == 1
    assert labels["X", ids[0][0]] == (bars[-1].available_time, [short, long])
    with pytest.raises(ValueError):
        _labels(("X", dict(episode, split="validation"), ids, 10))


def test_joint_fit_excludes_early_label_if_late_horizon_overlaps():
    def row(i, j, end, x):
        return ["X", i+"T21:00:00Z", j+"T21:00:00Z", end+"T21:00:00Z", [x]*7, [x]*4]
    rows = [row("2017-12-06", "2017-12-07", "2017-12-21", 1.),
            row("2017-12-13", "2017-12-14", "2017-12-29", 2.),
            row("2017-12-29", "2018-01-02", "2018-01-17", 3.)]
    (_, y), _, _, norm = split(rows, 2018, "daily")
    assert y.tolist() == [[1.]*4] and norm["means"] == (1.,)*7


def test_joint_decisions_use_their_own_horizon_and_restore_every_prior():
    weights = np.zeros((16, 4, 8))
    weights[:, 0, 0] = .002
    weights[:, 3, 0] = .003
    pred, actions = horizon_summary(weights[:, :, :1].transpose(0, 2, 1))
    assert actions.tolist() == [[[-1, -1, -1], [1, 1, 1]]]
    record = dict(weights=weights.tolist(), metadata={}, forecast=pred.tolist(), decisions=actions.tolist())
    check_horizons(record, {}, np.zeros((1, 7)))
    record["decisions"][0][1][2] = 0
    with pytest.raises(AssertionError):
        check_horizons(record, {}, np.zeros((1, 7)))


def test_horizon_requires_registered_colab_inputs(tmp_path):
    assert protocol()["sessions"] == 10
    with pytest.raises(ValueError):
        validate({})
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path, horizon_study=True)


def test_horizon_gate_requires_paired_improvement_and_both_forecast_checks():
    from rl_stocks.evaluation.horizon import gate

    symbols = ["A", "B", "C"]
    dates = [f"2019-01-0{i}" for i in range(1, 7)]
    cells, flows = {}, {}
    for seed in (11, 23, 37):
        for arm in ("one", "ten"):
            key = f"{arm}-{seed}"
            yearly = {str(y): dict(sse=9, prior_sse=10) for y in (2018, 2019, 2020)}
            cells[key] = dict(score=.56 if arm == "ten" else .50, yearly=yearly,
                              groups=dict(stock=dict(excess_return=0, median_excess_return=0),
                                          etf=dict(excess_return=0)),
                              holding_drawdown=-.3, mean_max_drawdown=-.3)
            flows[key] = np.full((3, 6), float(arm == "ten"))

    def assess():
        return gate(cells, flows, dict(score=.51), symbols, dates)

    assert assess()["passed"]
    flows["ten-11"][:] = [0, 6, 0, 0, 0, 0]
    assert not assess()["seeds"]["11"]["economic_passed"]
    assert assess()["passing_seeds"] == 2
    yearly = cells["ten-23"]["yearly"]
    yearly["2020"]["sse"] = 13
    assert not assess()["seeds"]["23"]["predictive_passed"]
    assert not assess()["passed"]
    yearly["2020"]["sse"] = yearly["2018"]["sse"] = 10
    assert assess()["seeds"]["23"]["ten"]["skill"] > 0
    assert not assess()["passed"]
    del flows["one-11"]
    with pytest.raises(ValueError, match="pairs"):
        assess()


def test_horizon_errors_score_only_mature_labels_and_rank_stocks_only():
    from rl_stocks.evaluation.horizon import errors

    keys = [(symbol, day, day) for day in ("2018", "2019") for symbol in ("A", "B", "ETF")]
    pred = np.array([[0, 1], [0, 2], [0, -5]] * 2, dtype=float)
    actual = np.array([[0, 1], [0, 2], [0, 5]], dtype=float)
    result = errors(keys, pred, actual, np.zeros(2), {"A", "B"})
    assert result["rows"] == 3 and result["predictions"] == 6
    assert result["sse"] == 100 and result["prior_sse"] == 30
    assert result["ranks"]["valid"] == 1 and result["ranks"]["mean"] == pytest.approx(1)
    with pytest.raises(ValueError, match="aligned"):
        errors(keys, pred[:-1], actual, np.zeros(2), {"A", "B"})
