import numpy as np
import pytest

from rl_stocks.models.panel import check, decisions, predict
from rl_stocks.training.supervised.panel import aggregate, split, validate
from rl_stocks.training.supervised.carry_runner import run


def test_aggregate_uses_only_simultaneous_features_and_mature_ten_day_targets():
    names = sorted(["SPY", "QQQ", "IWM", "DIA"] + [f"A{i}" for i in range(22)])
    rows = [[s+"-train-0", "2018-01-02T21:15:00Z", "2018-01-03T21:15:00Z", "2018-01-18T21:15:00Z",
             [float(i)]*7, [99, 99, float(i), -float(i)]] for i, s in enumerate(names)]
    assert aggregate(rows)[0][3:] == [[12.5]*7, [12.5, -12.5]]
    rows[0][1] = "2018-01-02T21:30:00Z"
    with pytest.raises(ValueError):
        aggregate(rows)
    with pytest.raises(ValueError):
        aggregate(rows[1:])
    for row in rows:
        row[1], row[3] = rows[0][1], None
    with pytest.raises(ValueError):
        aggregate(rows)
    for row in rows:
        row[5] = None
    assert aggregate(rows)[0][4] is None


def test_split_purges_overlapping_outcomes_and_freezes_preprocessing():
    def row(start, execution, release, x):
        return [start+"T21:15:00Z", execution+"T21:15:00Z", release+"T21:15:00Z", [x]*7, [x, x]]
    rows = [row("2017-11-01", "2017-11-02", "2017-11-17", 1),
            row("2017-12-13", "2017-12-14", "2017-12-29", 20),
            row("2017-12-29", "2018-01-02", "2018-01-17", 40)]
    (_, labels), _, _, normalizer = split(rows, 2018)
    assert labels.tolist() == [[1, 1]] and normalizer["means"] == (1.,)*7
    rows[-1][3] = [1000]*7
    assert split(rows, 2018)[-1] == normalizer


def test_native_outputs_and_frozen_requests_must_agree():
    leaf = dict(feature=[-2], children_left=[-1], children_right=[-1], threshold=[-2.],
                value=[[.01, -.01]])
    x = np.zeros((2, 7))
    forests = [[leaf]*32]*16
    weights = np.zeros((16, 2, 8))
    weights[:, :, 0] = [.01, -.01]
    for arm, model in (("ridge", weights), ("trees", forests)):
        meta = dict(arm=arm)
        pred, sides = decisions(predict(model, arm, x))
        assert np.all(sides == -1)
        record = dict(weights=model, metadata=meta, forecast=pred.tolist(), decisions=sides.tolist())
        check(record, meta, x)
        record["decisions"][0][0] = 0
        with pytest.raises(AssertionError):
            check(record, meta, x)
        with pytest.raises(ValueError):
            predict(model, arm, x[:, :6])
    with pytest.raises(ValueError):
        predict([forests[0][:-1]]*16, "trees", x)


def test_panel_training_requires_colab_and_fixed_payload(tmp_path):
    with pytest.raises(ValueError):
        validate({})
    with pytest.raises(RuntimeError):
        run(tmp_path, panel_study=True)


def test_directional_error_cancels_equal_offsets_and_omits_incomplete_outcomes():
    from rl_stocks.evaluation.panel import errors

    actual = np.array([[1., 2.], [2., 5.]])
    pred = np.array([[2., 3.], [1., 4.], [10., 0.]])
    result = errors(pred, actual, np.zeros(2))
    assert result == dict(sse=0., prior_sse=10., scored_dates=2, forecasts=3)
    with pytest.raises(ValueError):
        errors(pred[:1], actual, np.zeros(2))


def test_panel_comparison_requires_both_references_and_dispersed_gains():
    from rl_stocks.evaluation.panel import gate

    cells, flows = {}, {"constant": np.full((3, 6), .5)}
    for seed in (11, 23, 37):
        for arm in ("trees", "ridge"):
            key = f"{arm}-{seed}"
            candidate = arm == "trees"
            yearly = {str(y): dict(sse=8 if candidate else 9, prior_sse=10) for y in (2018, 2019, 2020)}
            cells[key] = dict(score=.06 if candidate else 0., yearly=yearly,
                              groups=dict(stock=dict(excess_return=0, median_excess_return=0),
                                          etf=dict(excess_return=0)),
                              holding_drawdown=-.3, mean_max_drawdown=-.3)
            flows[key] = np.full((3, 6), float(candidate))

    def assess():
        return gate(cells, flows, dict(score=.03), ["A", "B", "C"], [f"2018-01-0{i}" for i in range(1, 7)])

    assert assess()["passed"]
    flows["constant"][:] = [-2., 1., 1., 1., 1., 1.]
    assert not assess()["passed"]
    flows["constant"][:] = .5
    cells["trees-11"]["yearly"]["2020"]["sse"] = 11
    assert assess()["passing_seeds"] == 2
    for y in ("2018", "2019"):
        cells["trees-23"]["yearly"][y]["sse"] = 9
    assert not assess()["passed"]
    assert assess()["seeds"]["23"]["trees_vs_ridge"] > 0
    del flows["ridge-11"]
    with pytest.raises(ValueError):
        assess()
