import numpy as np
import pytest

from rl_stocks.evaluation.panel import overlap_check
from rl_stocks.training.supervised import robust, robust_spec
from rl_stocks.training.supervised.carry_runner import run


def test_robust_input_and_fitting_guards(tmp_path):
    with pytest.raises(ValueError):
        robust.validate({})
    with pytest.raises(RuntimeError):
        run(tmp_path, robust_study=True)
    with pytest.raises(RuntimeError):
        robust.fit_huber(None, None, None, None)


def test_mad_clipping_and_unpenalized_intercept():
    spec = robust_spec.protocol()
    y = np.array([-100., -1., 0., 1., 100.])
    assert robust.scale(y, spec) == pytest.approx(1.345*1.4826)
    with pytest.raises(ValueError):
        robust.scale(np.ones(4), spec)
    x = np.column_stack((np.ones(5), [0., 0., 0., 0., 1.]))
    beta = np.array([2., 1.])
    g = robust.gradient(x, y+2, beta, 2., robust.penalty_vector(2, spec))
    np.testing.assert_allclose(g, [0., -.15])


def test_verify_each_draw_and_side_without_fit():
    x = np.zeros((5, 7))
    y = np.array([[-2., -1., 0., 1., 2.]]*2).T
    weights = np.zeros((2, 2, 8))
    draws = [np.arange(5), np.arange(4, -1, -1)]
    assert robust.verify_optimum(weights, (x, y), draws) < 1e-12
    weights[1, 1, 0] = .1
    with pytest.raises(ValueError, match="gradient"):
        robust.verify_optimum(weights, (x, y), draws)


def test_event_spanning_adjacent_outcomes_fails_even_if_pooled_gain_positive():
    dates = [f"session-{i:02}" for i in range(34)]
    prior, ridge = np.full(24, 3.), np.full(24, 2.)
    model = np.full(24, 1.)
    losses = {"huber-11": (model, prior), "ridge-11": (ridge, prior)}
    assert all(v["passed"] for v in overlap_check(losses, [11], dates).values())
    model[:] = 2.1
    model[4:15] = 1.
    assert model.sum() < ridge.sum()
    check = overlap_check(losses, [11], dates)
    assert check["prior"]["passed"] and not check["ridge"]["passed"]
    assert check["ridge"]["date"] == dates[14]
