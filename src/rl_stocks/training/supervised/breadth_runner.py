"""Train matched stock breadth trees only on the verified CPU worker."""

from pathlib import Path

from rl_stocks.training.supervised import breadth_spec
from rl_stocks.training.supervised.breadth_data import folds
from rl_stocks.training.supervised.logistic_worker import train
from rl_stocks.training.supervised.session_trees_runner import check_record, fit_trees


if __name__ == "__main__":
    train(Path.cwd(), study=breadth_spec, folds=folds, directory="breadth",
          fit_record=fit_trees, check_record=check_record)
