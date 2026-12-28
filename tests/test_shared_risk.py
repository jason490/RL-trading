import numpy as np
import pytest

from rl_stocks.evaluation.shared_risk import decompose, describe, lagged


def test_recent_rates_exclude_simultaneous_releases_and_future():
    t = [f"2019-01-0{i}T20:00:00+00:00" for i in range(1, 6)]
    y = np.array([[[0, 1], [0, 1]], [[0, 0], [1, 0]], [[1, 0], [1, 1]], [[1, 0], [0, 0]]])
    np.testing.assert_allclose(lagged(t[:4], y, t[2:4], 2), [[.25, .5], [.75, .25]])
    y[2:] = 0
    np.testing.assert_allclose(lagged(t[:4], y, [t[2]], 2), [[.25, .5]])
    with pytest.raises(ValueError):
        lagged(t[:4], y, [t[1]], 2)
    with pytest.raises(ValueError):
        lagged(t[:3]+[t[1]], y, [t[-1]], 2)


def test_distinct_peer_and_exact_error_partition():
    y = np.array([[1, 1, 0], [1, 0, 0]])
    d = describe(y, {"zero": np.zeros_like(y)})
    assert d["rate"] == .5 and d["majority_dates"] == 1
    assert d["peer_rate_given_loss"] == pytest.approx(1/3)
    assert d["models"]["zero"]["total"] == .5
    assert d["models"]["zero"]["shared"] == pytest.approx(5/18)
    assert decompose(np.array([[-1, 1]]))["shared"] == 0
    assert describe(np.zeros_like(y), {})["peer_rate_given_loss"] is None
