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
