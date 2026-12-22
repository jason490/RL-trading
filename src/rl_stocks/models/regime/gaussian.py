"""Two-state Gaussian hidden Markov filter with fixed, unfitted parameters."""

from dataclasses import dataclass
import math


@dataclass
class GaussianRegime:
    """One instance per episode. No backward smoothing or parameter estimation."""

    probability_up: float = .5

    def update(self, log_return, volatility, market_signal=0):
        if (not all(math.isfinite(v) for v in (log_return, volatility, self.probability_up))
                or not 0 <= self.probability_up <= 1 or volatility < 0
                or market_signal not in (-1, 0, 1)):
            raise ValueError("finite observations and a valid prior and breakout required")
        # Mean state duration 20 sessions. Unit variance and means +/-0.10
        # imply a log likelihood ratio of 0.20 times the standardized move.
        prior = .05 + .90 * self.probability_up
        move = max(-5., min(5., log_return / max(volatility, 1e-8)))
        odds = math.log(prior / (1 - prior)) + .20 * move
        # Assumed, uncalibrated evidence equivalent to a one-sigma move.
        odds += .20 * market_signal
        self.probability_up = 1 / (1 + math.exp(-odds))
        return self.probability_up

    def action(self):
        side = 1. if self.probability_up > .5 else -1. if self.probability_up < .5 else 0.
        return (side, 1., 1., 1.)
