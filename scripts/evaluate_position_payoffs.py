"""Replay accepted position payoff forecasts against the original holding paths."""

from rl_stocks.evaluation.position_payoffs import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.payoffs import verify
from rl_stocks.training.supervised import payoff_spec


def main():
    evaluate_session(evaluate=evaluate, verify=verify, spec=payoff_spec,
                     directory="payoffs", description=__doc__)


if __name__ == "__main__":
    main()
