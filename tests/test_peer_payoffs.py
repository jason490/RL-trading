import numpy as np
import pytest

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.training.supervised.carry_runner import run
from rl_stocks.training.supervised.peer import groups, protocol, relative, validate


def test_peer_centering_is_simultaneous_and_separates_funds():
    funds = np.array([True, True, False, False])
    x = np.array([[1], [5], [100], [104], [7], [7], [1], [3]])
    centered = relative(x, funds)
    np.testing.assert_array_equal(centered[:, 0], [-2, 2, -2, 2, 0, 0, -1, 1])
    x[4:] = 0
    np.testing.assert_array_equal(relative(x, funds)[:4], centered[:4])
    with pytest.raises(ValueError):
        relative(x[:-1], funds)


def test_peer_rejects_incomplete_duplicate_and_delayed_panels():
    accounts = sorted([f"{s}-train-0" for s in UNIVERSE] + [f"other{i}" for i in range(22)])
    rows = [[k, str(day), str(day+1), str(day+2)] for day in (1, 2) for k in accounts]
    assert groups(rows).sum() == 4
    for invalid in [rows[1:], rows[::-1], rows[:26]*2, rows[:-1]+[rows[-2]]]:
        with pytest.raises(ValueError):
            groups(invalid)
    rows[1][1] = "0"
    with pytest.raises(ValueError):
        groups(rows)


def test_peer_source_and_execution_constraints(tmp_path):
    assert protocol()["seeds"] == [11, 23, 37]
    with pytest.raises(ValueError):
        validate({"rows": []})
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path, peer_study=True)
