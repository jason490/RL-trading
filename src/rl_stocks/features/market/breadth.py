"""Synchronized price breadth over a fixed stock panel."""

import math
from statistics import mean, pstdev

from rl_stocks.data.validation.bars import timestamp

NAMES = ("volatility_20", "stock_mean_return_1", "stock_dispersion_1",
         "stock_fraction_negative_1", "stock_mean_volatility_20")


def breadth(stocks, decision):
    """Rows contain availability, one-day log return and 20-session volatility."""
    when = timestamp(decision)
    if len(stocks) != 22 or any(timestamp(t) != when or not math.isfinite(r)
                                or not math.isfinite(v) or v < 0 for t, r, v in stocks):
        raise ValueError("22 aligned stock observations required")
    returns = [r for _, r, _ in stocks]
    return [mean(returns), pstdev(returns), mean(r < 0 for r in returns), mean(v for _, _, v in stocks)]
