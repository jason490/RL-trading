import numpy as np
import pytest

from rl_stocks.evaluation.horizon_errors import decompose, summarize


def test_direction_and_level_errors_have_distinct_contributions():
    errors = np.array([[[1., 1.], [1., 1.]], [[-1., 1.], [1., -1.]]])
    result = decompose(errors)
    assert result["total"] == 8 and result["short"] == result["long"] == 4
    assert result["level_shared"] == result["direction_within"] == 4
    assert result["direction_shared"] == result["level_within"] == 0
    assert decompose(errors[:, ::-1]) == result
    assert decompose(errors[:, :, ::-1]) == result


def test_pool_squared_errors_before_calculating_relative_reduction():
    control = decompose(np.ones((1, 2, 2)))
    rows = [dict(model=control, prior=decompose(2*np.ones((1, 2, 2)))),
            dict(model=control, prior=control)]
    result = summarize(rows)
    assert result["total"] == dict(sse_saved=12., relative_reduction=.6)
    assert result["direction"]["relative_reduction"] is None


@pytest.mark.parametrize("values", [np.empty((0, 26, 2)), np.ones((2, 3)), np.ones((1, 2, 3)),
                                    np.array([[[np.inf, 1]]])])
def test_reject_invalid_panels(values):
    with pytest.raises(ValueError):
        decompose(values)
