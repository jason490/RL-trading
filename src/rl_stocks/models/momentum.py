"""Sign of 252-session momentum using exact split-adjusted price endpoints."""

from collections import deque
import math


class TimeSeriesMomentum:
    def __init__(self):
        self.prices = deque(maxlen=253)

    def update(self, adjusted_close):
        if not math.isfinite(adjusted_close) or adjusted_close <= 0:
            raise ValueError("positive split-adjusted close required")
        self.prices.append(adjusted_close)

    def action(self):
        if len(self.prices) < 253:
            raise ValueError("one trading year of causal history required")
        trend = self.prices[-1] - self.prices[0]
        return (float((trend > 0) - (trend < 0)), 1., 1., 1.)
