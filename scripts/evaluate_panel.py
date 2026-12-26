"""Evaluate the accepted daily panel payoff comparison."""

from rl_stocks.evaluation.panel import evaluate
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.panel import verify
from rl_stocks.training.supervised import panel_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=panel_spec, directory="panel", description=__doc__)
