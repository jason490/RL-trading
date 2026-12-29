"""Compare lagged VIX with frozen realized-volatility and price trees."""

from rl_stocks.evaluation.breadth_risk import evaluate_features
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.runtime.colab.vix_risk import verify
from rl_stocks.training.supervised import vix_risk_spec as study
from rl_stocks.training.supervised.vix_risk_data import folds


def evaluate(data, payload, folder):
    spec = study.protocol()
    result = evaluate_features(data, payload, folder, spec, folds, "vix")
    return dict(result, vix_source=spec["source"], historical_publication_verified=False)


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="vix_risk", description=__doc__)
