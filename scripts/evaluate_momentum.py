"""Evaluate the paired one-session EMA/SMI comparison."""

from rl_stocks.evaluation.momentum import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.momentum import verify
from rl_stocks.training.supervised import momentum_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=momentum_spec, directory="momentum", description=__doc__)
