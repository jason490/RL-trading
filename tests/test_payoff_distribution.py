import numpy as np
import pytest

from rl_stocks.models.payoff_distribution import positions, predict, summarize
from rl_stocks.training.supervised.distribution_data import classes, training_statistics, validate
from rl_stocks.training.supervised.distribution_runner import check_record, encode, run
from rl_stocks.training.supervised.downside_data import panel_split
from rl_stocks.training.supervised.downside_runner import encode as binary_export


def test_fold_means_exclude_unreleased_and_probe_labels():
    def row(start, first, end, payoff):
        return ["A", start + "T21:00:00Z", first, end + "T21:00:00Z", [payoff] * 7, [payoff, -payoff]]

    rows = [row("2017-11-22", "2017-11-24", "2017-11-30", -.03),
            row("2017-12-01", "2017-12-04", "2017-12-08", 0.),
            row("2017-12-11", "2017-12-12", "2017-12-18", .03),
            row("2017-12-21", "2017-12-22", "2017-12-29", .15),
            row("2017-12-29", "2018-01-02", "2018-01-08", .4)]
    (_, y), (_, future), _, norm = panel_split(rows, 2018, "daily")
    assert y.shape == (3, 2) and future[0, 0] == .4 and norm["means"] == (0.,) * 7
    labels = classes(y, .03)
    assert labels.tolist() == [[0, 2], [1, 1], [2, 0]]
    assert training_statistics(y, labels)["values"] == [[-.03, 0., .03]] * 2
    with pytest.raises(ValueError):
        training_statistics(y[:2], labels[:2])
    with pytest.raises(ValueError):
        validate({"rows": rows})


def test_multinomial_export_restores_probabilities_and_rejects_drift():
    meta = {"values": [[-.04, 0, .05]] * 2}
    weights = np.zeros((16, 2, 3, 2))
    weights[:, :, 2, 0] = np.log(2)
    x = np.ones((2, 1))
    native = np.broadcast_to([.25, .25, .5], (16, 2, 2, 3))
    record = encode(meta, weights, native)
    summary = check_record(record, meta, x)
    np.testing.assert_allclose(summary["expected"], .015)
    np.testing.assert_allclose(summary["sd"], 0., atol=1e-15)
    record["weights"][0][0][0][0] = 1
    with pytest.raises(AssertionError):
        check_record(record, meta, x)
    with pytest.raises(ValueError):
        predict(weights[:-1], x)
    with pytest.raises(ValueError):
        summarize(native * .5, meta["values"])


def test_both_payoff_tails_and_date_uncertainty_change_decisions():
    p = np.zeros((16, 4, 2, 3))
    p[:, :, 0, 2] = 1
    p[:, :, 1, 0] = 1
    p[:, 0, 1] = [.3, .2, .5]
    p[:, 1, 0] = [0., 1., 0.]
    p[:8, 2, 1] = [0., 0., 1.]
    summary = summarize(p, [[-.04, 0., .04]] * 2)
    assert positions(summary).tolist() == [1, 0, 1, -1]


def test_shared_binary_export_preserves_shape_and_class_order():
    record = binary_export({}, np.ones((16, 2, 1, 2)), np.broadcast_to([.75, .25], (16, 3, 2, 2)))
    assert np.shape(record["weights"]) == (16, 2, 2)
    assert record["predictions"] == [[.25, .25]] * 3


def test_multinomial_worker_refuses_local_fit(tmp_path):
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path)
    assert not list(tmp_path.iterdir())


def test_multiclass_score_counts_both_actions_and_all_three_outcomes():
    from rl_stocks.evaluation.payoff_distribution import score

    labels = np.array([[2, 0], [0, 2], [1, 1]])
    truth = np.eye(3)[labels]
    forecasts = {"probabilities": truth, "expected": np.array([[.1, -.1], [-.1, -.1], [0., .1]]),
                 "sd": np.zeros((3, 2))}
    result = score(labels, forecasts, np.ones((2, 3)) / 3)
    assert result["sse"] == 0 and result["prior_sse"] == pytest.approx(4.)
    assert result["high_risk"] == 2
    assert result["skipped_long_losses"] == result["skipped_long_gains"] == 1
    assert result["short_requests"] == result["short_gains"] == 1
    assert result["short_losses"] == 0
