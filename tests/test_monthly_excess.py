import numpy as np
import pytest

from rl_stocks.evaluation.monthly_excess import MONTHS, curve, describe


def test_monthly_gains_are_differences_of_original_capital():
    gains = [5, -2, 3]+[0]*21+[2, 4, -1]+[0]*9
    holding = np.zeros(36)
    row = describe(np.column_stack((np.cumsum(gains)/100, holding)))
    assert row["strongest"] == "2018-01"
    assert row["positive_months"] == 4
    assert row["without_strongest_quarter"] == pytest.approx(5)
    assert row["without_three"] == pytest.approx(-1)
    assert row["excluding_march"] == pytest.approx(12)
    assert row["without_2020"] == pytest.approx(6)


def test_history_requires_complete_panel_and_published_totals():
    history = dict(columns=["model", "buy_hold"], monthly_cumulative=dict.fromkeys(MONTHS, [.2, .3]))
    row = dict(net=.2, holding=.3, history=history)
    assert curve(row).shape == (36, 2)
    with pytest.raises(AssertionError):
        curve(dict(row, net=.25))
    del history["monthly_cumulative"]["2019-12"]
    with pytest.raises(ValueError):
        curve(row)
