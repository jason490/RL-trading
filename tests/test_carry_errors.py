import numpy as np
import pytest

from rl_stocks.evaluation.carry_errors import rank_correlation


def test_stock_rank_order_is_within_date_and_counts_undefined_days():
    keys = [(sym, day) for day in ['a', 'b', 'c'] for sym in ['X', 'Y', 'Z', 'ETF']]
    x = np.array([[0., i] for i in [3, 2, 2, -10, 3, 2, 1, 100, 0, 0, 0, 1]])
    y = np.array([[0., i] for i in [6, 4, 4, 99, 1, 2, 3, 100, 1, 2, 3, 2]])
    stocks = {'X', 'Y', 'Z'}
    ranks = rank_correlation(keys, x, y, stocks)
    assert ranks['valid'] == 2 and ranks['undefined'] == 1
    assert ranks['mean'] == pytest.approx(0)
    assert ranks['positive'] == 1
    with pytest.raises(ValueError):
        rank_correlation(keys, x, y, stocks | {'missing'})
    with pytest.raises(ValueError):
        rank_correlation(keys, x*0, y, stocks)
    with pytest.raises(ValueError):
        rank_correlation(keys[1:], x[1:], y[1:], stocks)
