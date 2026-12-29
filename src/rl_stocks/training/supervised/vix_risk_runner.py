"""Fit the registered lagged VIX models in the inspected CPU runtime."""

from pathlib import Path

from rl_stocks.training.supervised import vix_risk_spec
from rl_stocks.training.supervised.logistic_worker import train
from rl_stocks.training.supervised.session_trees_runner import check_record, fit_trees
from rl_stocks.training.supervised.vix_risk_data import folds


if __name__ == "__main__":
    train(Path.cwd(), study=vix_risk_spec, folds=folds, directory="vix_risk",
          fit_record=fit_trees, check_record=check_record)
