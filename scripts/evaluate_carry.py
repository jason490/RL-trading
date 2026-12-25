"""Evaluate the accepted first eligible overnight comparison."""

from rl_stocks.evaluation.carry import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.carry import verify
from rl_stocks.training.supervised import carry_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=carry_spec, directory="carry", description=__doc__)
