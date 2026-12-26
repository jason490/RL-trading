"""Evaluate the accepted paired holding horizon comparison."""

from rl_stocks.evaluation.horizon import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.horizon import verify
from rl_stocks.training.supervised import horizon_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=horizon_spec, directory="horizon", description=__doc__)
