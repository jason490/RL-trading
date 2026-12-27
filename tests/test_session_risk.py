import numpy as np
import pytest

from rl_stocks.evaluation.session_risk import compare, gate
from rl_stocks.training.supervised.session_risk_data import labels, split, validate
from rl_stocks.training.supervised.session_risk_runner import check_record


def test_binary_payoffs_use_full_execution_only():
    assert labels([-.02, -.019, .1, -.2], .02) == [1, 0]
    with pytest.raises(ValueError):
        labels([-.1, .1], .02)
    with pytest.raises(ValueError):
        validate({})


def test_excludes_label_released_at_first_decision_and_future_scaling():
    def row(decision, entry, release, vol):
        return ["A", *[x+"T21:15:00+00:00" for x in (decision, entry, release)], [9., vol]+[0.]*17, [0, 1]]

    rows = [row("2017-12-26", "2017-12-27", "2017-12-28", 2.),
            row("2017-12-27", "2017-12-28", "2017-12-29", 1000.),
            row("2017-12-29", "2018-01-02", "2018-01-03", 2000.)]
    for arm in ("volatility", "separated"):
        fit, probe, _, norm = split(rows, 2018, arm)
        assert len(fit[0]) == len(probe[0]) == 1
        assert norm["means"][norm["names"].index("volatility_20")] == 2.


def test_probabilities_reject_schema_or_prediction_drift():
    x = np.ones((2, 19))
    meta = dict(arm="separated")
    record = dict(metadata=meta, predictions=[[.5, .5]]*2, weights=np.zeros((16, 2, 20)))
    np.testing.assert_allclose(check_record(record, meta, x), .5)
    with pytest.raises(ValueError):
        check_record(record, meta, x[:, :1])
    record["predictions"][0][0] = .51
    with pytest.raises(AssertionError):
        check_record(record, meta, x)


INTERVALS = [("2018-01-02", "2018-01-03"), ("2019-01-02", "2019-01-03"),
             ("2020-02-28", "2020-03-02"), ("2020-03-02", "2020-03-03"),
             ("2020-03-31", "2020-04-01")]


def test_deletion_covers_entry_and_exit_and_does_not_double_count_march():
    ref = np.full((5, 2), .25)
    model = np.array([[.24, .24], [.27, .27], [.10, .10], [.10, .10], [.2, .2]])
    result = compare(model, ref, INTERVALS)
    assert result["strongest_session"] == "2020-03-02"
    assert result["without_strongest_sse_gain"] == pytest.approx(.08)
    assert result["without_march_sse_gain"] == pytest.approx(-.02)
    assert not result["passed"]
    with pytest.raises(ValueError):
        compare(model, ref, INTERVALS[:-1]+[("2020-03-31", "2021-01-01")])


def test_both_sides_references_and_paired_seed_gate():
    ref = np.full((5, 2), .25)
    good = dict(prior=ref, volatility=ref, separated=ref*.8)
    bad = dict(good, separated=ref*[.8, 1.01])
    assert gate({11: good, 23: good, 37: bad}, INTERVALS)["passed"]
    assert not gate({11: good, 23: bad, 37: bad}, INTERVALS)["passed"]
    assert not gate(dict.fromkeys((11, 23, 37), dict(good, volatility=ref*.7)), INTERVALS)["passed"]
    with pytest.raises(ValueError):
        gate({11: good}, INTERVALS)
