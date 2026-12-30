"""Compare the probability trees to matched logistic, historical and volatility forecasts."""

import json

from rl_stocks.evaluation.risk_calibration import STUDY
from rl_stocks.evaluation.session_risk import score_panel
from rl_stocks.evaluation.supervised_session import evaluate_session
from rl_stocks.inference.bundle import checksum
from rl_stocks.runtime.colab.session_trees import verify
from rl_stocks.training.supervised import session_trees_spec as study
from rl_stocks.training.supervised.session_risk_runner import check_record as check_logistic
from rl_stocks.training.supervised.session_trees_runner import check_record


def reference():
    source = STUDY / "evaluation.json"
    if checksum(source) != study.protocol()["reference"]:
        raise ValueError("unmodified logistic control required")
    report = json.loads(source.read_bytes())
    root = study.ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/session_risk"

    def logistic(name, meta, xp):
        path = root / (name + ".json")
        if checksum(path) != report["model_files"][path.name]:
            raise ValueError("changed logistic control")
        return check_logistic(json.loads(path.read_bytes()), meta, xp)

    return logistic


def evaluate(data, payload, folder):
    result = score_panel(data, payload, folder, check_record, logistic=reference())
    result["reference"] = study.protocol()["reference"]
    return result


if __name__ == "__main__":
    evaluate_session(evaluate=evaluate, verify=verify, spec=study, directory="session_trees", description=__doc__)
