"""Fixed time-series momentum predictor on split-continuous log returns."""

from collections import deque
import math


class TimeSeriesMomentum:
    def __init__(self):
        self.returns = deque(maxlen=252)

    def update(self, log_return):
        if not math.isfinite(log_return):
            raise ValueError("finite log return required")
        self.returns.append(log_return)

    def action(self):
        if len(self.returns) < 252:
            raise ValueError("one trading year of causal history required")
        trend = math.fsum(self.returns)
        return (float((trend > 0) - (trend < 0)), 1., 1., 1.)
