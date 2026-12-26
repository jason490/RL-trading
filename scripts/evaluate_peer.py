"""Evaluate the accepted paired peer payoff comparison."""

from rl_stocks.evaluation.peer import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.peer import verify
from rl_stocks.training.supervised import peer_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=peer_spec, directory="peer", description=__doc__)
