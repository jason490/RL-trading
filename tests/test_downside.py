import numpy as np
import pytest

from rl_stocks.models.downside import positions, predict
from rl_stocks.training.supervised.downside_data import draws, panel, split, validate
from rl_stocks.training.supervised.downside_runner import check_record, run


def test_date_clusters_are_whole_paired_and_reproducible():
    ids = draws(20, 11, 16, size=4)
    assert ids.shape == (16, 20)
    assert np.all(ids[:, ::4] % 4 == 0)
    assert np.all(np.diff(ids.reshape(-1, 4), axis=1) == 1)
    np.testing.assert_array_equal(ids, draws(20, 11, 16, size=4))
    assert not np.array_equal(ids, draws(20, 23, 16, size=4))
    with pytest.raises(ValueError):
        draws(19, 11, 16, size=4)


def test_risk_panel_and_fold_cutoff():
    def row(start, first, end, value):
        return [[name, start + "T21:00:00Z", first, end + "T21:00:00Z",
                 [0., value, 0., 0., 0., 0., 0.], [0, 1]] for name in ("A", "B")]
    rows = (row("2017-12-14", "2017-12-15", "2017-12-21", 2.)
            + row("2017-12-21", "2017-12-22", "2017-12-29", 500.)
            + row("2017-12-29", "2018-01-02", "2018-01-08", 1000.))
    panel(rows, size=2)
    for arm, width in (("volatility", 1), ("daily", 7)):
        (x, _), (xp, _), _, norm = split(rows, 2018, arm)
        assert x.shape == xp.shape == (2, width)
        assert max(norm["means"]) == 2.
    with pytest.raises(ValueError):
        panel(rows[:-1], size=2)
    with pytest.raises(ValueError):
        panel(rows[:2] + rows[:2], size=2)
    with pytest.raises(ValueError):
        split(rows, 2021, "daily")
    with pytest.raises(ValueError):
        validate({"rows": rows})


def test_risk_decisions_are_from_paired_probabilities_only():
    assert positions([[.75, .249], [.099, .25], [.10, .25], [.35, .8]]).tolist() == [1, -1, 0, 0]
    x = np.array([[0.], [1.]])
    weights = np.tile([[0., 1.], [0., -1.]], (16, 1, 1))
    p = predict(weights, x)
    np.testing.assert_allclose(p, [[.5, .5], [.7310585786300049, .2689414213699951]])
    record = dict(metadata={"seed": 11}, predictions=p.tolist(), weights=weights)
    check_record(record, {"seed": 11}, x)
    with pytest.raises(ValueError):
        check_record(record, {"seed": 37}, x)
    with pytest.raises(ValueError):
        predict(weights, np.ones((2, 7)))
    with pytest.raises(ValueError):
        positions([[np.nan, .2]])
    with pytest.raises(ValueError):
        predict(weights[:-1], x)


def test_risk_worker_refuses_local_fits(tmp_path):
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path)
    assert not list(tmp_path.iterdir())
