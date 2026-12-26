import numpy as np
import pytest
from test_core import bar

from rl_stocks.evaluation.flat_entry import gate, remove_entry_hurdle
from rl_stocks.models.carry import summarize
from rl_stocks.training.supervised.carry_data import outcome_details


def test_constant_prices_leave_only_round_trip_expenses_and_short_borrow():
    y, costs = outcome_details(bar(), bar("2020-01-03"), bar("2020-01-06"), 2.)
    for i, charges in enumerate(costs):
        assert charges["fills"] == 2
        assert charges["fees"] == pytest.approx(19.98)
        assert charges["impact"] == pytest.approx(39.96)
        assert charges["borrow"] == pytest.approx(99900*.03/252 if i == 0 else 0.)
        assert y[i] == pytest.approx(-sum(charges[k] for k in ("fees", "impact", "borrow")) / 100000)


def test_only_flat_decisions_change_and_uncertainty_remains():
    p = np.zeros((16, 5, 4))
    p[:, 0, :2] = -.001
    p[:8, 1, 0] = .002
    p[8:, 1, 0] = -.001
    p[:, 2, 1] = .0004
    p[:, 3, 0] = .002
    p[:, 4, :2] = .0002
    _, old = summarize(p)
    original = old.copy()
    changed, reasons = remove_entry_hurdle(p, old)
    assert reasons == ["no_positive_mean", "uncertainty", "fixed_margin", "entered", "fixed_margin"]
    assert changed[:, 1].tolist() == [0, 0, 1, -1, -1]
    np.testing.assert_array_equal(original, old)
    np.testing.assert_array_equal(changed[:, ::2], old[:, ::2])
    old[0, 1] = 1
    with pytest.raises(ValueError):
        remove_entry_hurdle(p, old)


def test_require_paired_controls_and_best_date_protection():
    pairs = {}
    for seed in (11, 23, 37):
        v = dict(score=.56, holding_drawdown=-.3, mean_max_drawdown=-.3,
                 groups=dict(stock=dict(excess_return=0, median_excess_return=0),
                             etf=dict(excess_return=0)))
        pairs[seed] = v, dict(score=.50), dict(score=.53), np.ones((3, 6))

    def check():
        return gate(pairs, dict(score=.51), ["A", "B", "C"], [str(i) for i in range(6)])

    assert check()["passed"]
    pairs[11][2]["score"] = .57
    assert check()["passing_seeds"] == 2
    pairs[23][3][:] = [6, 0, 0, 0, 0, 0]
    assert not check()["passed"]
    del pairs[37]
    with pytest.raises(ValueError):
        check()
