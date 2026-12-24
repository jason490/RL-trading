"""Replay accepted downside risk probabilities against the original holding paths."""

from rl_stocks.evaluation.downside import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.downside import verify
from rl_stocks.training.supervised import downside_spec


def main():
    evaluate_session(evaluate=evaluate, verify=verify, spec=downside_spec,
                     directory="downside", description=__doc__)


if __name__ == "__main__":
    main()
