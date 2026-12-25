"""Evaluate accepted three-class payoff forecasts against matched holdings."""

from rl_stocks.evaluation.payoff_distribution import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.distribution import verify
from rl_stocks.training.supervised import distribution_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=distribution_spec,
                     directory="distribution", description=__doc__)
