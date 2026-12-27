import numpy as np
import pytest

from rl_stocks.evaluation.indicator_overlap import compare, economic_screen


def test_scored_residuals_exclude_terminal_but_requests_include_terminal():
    pred = np.array([1., 0., -1., 2.])
    a = pred, np.ones(4)
    b = pred.copy(), np.array([1, 1, 1, -1])
    b[0][-1] = -20.
    result = compare(a, b, np.zeros(3))
    assert result["residual_correlation"] == pytest.approx(1)
    assert result["prediction_correlation"] < .5
    assert result["request_disagreements"] == result["sign_disagreements"] == 1
    with pytest.raises(ValueError):
        compare(a, b, np.zeros(5))


def test_economic_admission_checks_both_mean_and_seed_breadth():
    def account(net):
        return dict(groups=dict(stock=dict(excess_return=net, median_excess_return=0.),
                                etf=dict(excess_return=0.)), mean_max_drawdown=-.2, holding_drawdown=-.2)

    def check(values):
        return economic_screen(list(map(account, values)), .02, 2)["passed"]

    assert check([0., 0., -.03])
    assert not check([0., 0., -.09])
    assert not check([.3, -.05, -.05])
