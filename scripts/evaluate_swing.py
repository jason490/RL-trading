"""Evaluate the paired one-session SwingTrend comparison."""

from rl_stocks.evaluation.momentum import evaluate_swing
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.swing import verify
from rl_stocks.training.supervised import swing_spec


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate_swing, verify=verify, spec=swing_spec, directory="swing", description=__doc__)
