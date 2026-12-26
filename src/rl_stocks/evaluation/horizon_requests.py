"""Compare raw payoff rankings with accepted requests without changing policy."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.peer_requests import sequences
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.horizon_spec import PAYLOAD, ROOT, protocol

STUDY = ROOT / "results/holding-horizon-2026-12-26"
EVALUATION = "58afb7004d097155ca588c0ede1060edb0d3876b2547b834378180529655566c"


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("verified horizon report required")
    report = json.loads(source.read_bytes())
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/horizon"
    rows = read_dataset(ROOT / "data/datasets" / PAYLOAD)["rows"]
    spec = protocol()
    cells = {}
    for seed in spec["seeds"]:
        records = {arm: [] for arm in spec["arms"]}
        for year in spec["years"]:
            path = folder / f"{year}-{seed}.json"
            if checksum(path) != report["model_files"][path.name]:
                raise ValueError("forecast file changed")
            data = json.loads(path.read_bytes())
            ids = [r[:3] for r in rows if r[2][:4] == str(year)]
            if digest(ids) != data["metadata"]["keys_sha256"]:
                raise ValueError("decision order changed")
            for key, pred, sides in zip(ids, data["forecast"], data["decisions"], strict=True):
                for i, arm in enumerate(spec["arms"]):
                    records[arm].append((key[0], pred[2*i:2*i+2], sides[i]))
        for arm, steps in records.items():
            name = f"{arm}-{seed}"
            cells[name] = sequences(steps)
            if cells[name]["requests"] != report["cells"][name]["requests"]:
                raise ValueError("request counts changed")
    return dict(cells=cells, evaluation_sha256=EVALUATION, alternate_policy_evaluated=False,
                training_performed=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "requests.json", (json.dumps(audit(), indent=2, sort_keys=True) + "\n").encode())
