"""Evaluate paired robust regressions after verified CPU shutdown."""

from rl_stocks.evaluation.panel import evaluate_robust
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.robust import verify
from rl_stocks.training.supervised import robust_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate_robust, verify=verify, spec=robust_spec, directory="robust", description=__doc__)
