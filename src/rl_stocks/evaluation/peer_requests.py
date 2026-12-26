"""Reporting-only audit of observed request sequences and highest forecast payoffs."""

from collections import Counter
import json

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.peer_spec import PAYLOAD, ROOT, protocol

STUDY = ROOT / "results/peer-payoffs-2026-12-26"
EVALUATION = "bcf995f739472fa858dae8be3596caba8582dcb3fbd3e4ae3d6b6a8b94048fce"


def sequences(records):
    previous, counts, requests, leading = {}, Counter(), Counter(), Counter()
    switches = 0
    margin = protocol()["margin"]
    for key, forecast, actions in records:
        prior = previous.get(key, 1)
        if len(actions) != 3 or len(forecast) < 2:
            raise ValueError("incomplete forecast or actions")
        side = actions[prior+1]
        scores = [forecast[0], 0., forecast[1]]
        if (not np.isfinite(scores).all() or side not in (-1, 0, 1)
                or (side != prior and scores[side+1] <= scores[prior+1] + margin)):
            raise ValueError("invalid accepted peer switch")
        best = "tie" if scores.count(max(scores)) > 1 else str(scores.index(max(scores))-1)
        counts[f"{prior}/{best}/{side}"] += 1
        leading[best] += 1
        switches += int(side != prior)
        requests[str(side)] += 1
        previous[key] = side
    return dict(highest_mean=dict(leading), requests=dict(requests), switches=switches,
                previous_best_requested=dict(counts))


def audit():
    source = STUDY / "evaluation.json"
    if checksum(source) != EVALUATION:
        raise ValueError("verified peer report required")
    report = json.loads(source.read_bytes())
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/peer"
    rows = read_dataset(ROOT / "data/datasets" / PAYLOAD)["rows"]
    keys = {year: [r[:3] for r in rows if r[2][:4] == str(year)] for year in protocol()["years"]}
    cells = {}
    for name, cell in report["cells"].items():
        records = []
        for year, ids in keys.items():
            path = folder / f"{year}-{name}.json"
            if checksum(path) != report["model_files"][path.name]:
                raise ValueError("accepted forecast changed")
            data = json.loads(path.read_bytes())
            if digest(ids) != data["metadata"]["keys_sha256"]:
                raise ValueError("decision order changed")
            records.extend(zip((k[0] for k in ids), data["forecast"], data["decisions"], strict=True))
        cells[name] = sequences(records)
        if cells[name]["requests"] != cell["requests"] or len(records) != 19136:
            raise ValueError("request counts changed")
    return dict(cells=cells, evaluation_sha256=EVALUATION, alternate_policy_evaluated=False,
                training_performed=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "requests.json", (json.dumps(audit(), indent=2, sort_keys=True) + "\n").encode())
