import numpy as np
import pytest

from rl_stocks.evaluation.momentum import one_session
from rl_stocks.features.momentum.ema_smi import NAMES
from rl_stocks.features.registry.assemble import NAMES as DAILY
from rl_stocks.models.carry import predict
from rl_stocks.training.supervised.carry_data import split_features
from rl_stocks.training.supervised.carry_runner import run
from rl_stocks.training.supervised.momentum_data import validate
from rl_stocks.training.supervised.momentum_spec import protocol


def test_payload_and_colab_guard(tmp_path):
    assert protocol()["arms"] == ["ridge", "momentum"]
    with pytest.raises(ValueError):
        validate({})
    with pytest.raises(RuntimeError):
        run(tmp_path, momentum_study=True)


def test_seven_and_thirteen_inputs_use_same_purged_past():
    def row(start, execution, release, level):
        times = [date+"T21:15:00Z" for date in (start, execution, release)]
        return ["X", *times, [level]*12+[1.], [level]*4]

    rows = [row("2017-11-01", "2017-11-02", "2017-11-17", 1.),
            row("2017-12-13", "2017-12-14", "2017-12-29", 4.),
            row("2017-12-29", "2018-01-02", "2018-01-17", 8.)]
    left = split_features(rows, 2018, DAILY)
    right = split_features(rows, 2018, DAILY + NAMES)
    assert left[2] == right[2]
    assert right[3]["means"] == (1.,)*12 + (0.,)
    for (x, y), (wide, same) in zip(left[:2], right[:2], strict=True):
        np.testing.assert_array_equal(x, wide[:, :7])
        np.testing.assert_array_equal(y, same)
    w = np.zeros((16, 4, 14))
    assert predict(w, right[1][0]).shape == (16, 1, 4)
    with pytest.raises(ValueError):
        predict(w, left[1][0])


def test_ignored_ten_session_outputs_and_terminal_labels():
    pred = np.array([[.1, .3, 4., 5.], [.3, .1, 8., 2.]])
    observed = np.array([[.1, .3, -4., -7.]])
    sides = np.ones((2, 2, 3), dtype=int)
    sides[:, 1] = -1
    stats, chosen = one_session(pred, sides, observed, np.zeros(4))
    assert stats["sse"] == 0 and stats["prior_sse"] == pytest.approx(.04)
    assert stats["forecasts"] == 2 and stats["scored_dates"] == 1
    assert (chosen == 1).all()
