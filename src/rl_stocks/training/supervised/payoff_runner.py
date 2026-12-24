"""Fit one predeclared multi-output forest per seed and forward fold on Colab CPU."""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.provenance import repository_state, source_identity
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.payoffs import directions, export, position_means, predict, restore
from rl_stocks.training.checkpoint_export import export_artifacts
from rl_stocks.training.supervised.forest_spec import verify_forest_environment
from rl_stocks.training.supervised.payoff_data import split, validate
from rl_stocks.training.supervised.payoff_spec import PAYLOAD, PROTOCOL, protocol


def folds(data):
    spec = protocol()
    rows = validate(data)["rows"]
    for year in spec["years"]:
        (x, y, sides), probe, keys, norm = split(rows, year)
        means = position_means(y, sides).tolist()
        for seed in spec["seeds"]:
            meta = dict(year=year, seed=seed, training_rows=len(y), probe_rows=len(keys),
                        normalizer=norm, position_means=means, keys_sha256=digest(keys))
            yield f"{year}-{seed}", meta, (x, y), probe


def check_record(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("payoff fold or preprocessing mismatch")
    trees = restore(record["weights"])
    p = predict(trees, xp)
    native = np.asarray(record["predictions"])
    np.testing.assert_allclose(p, native, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(directions(p), directions(native))
    return trees, p


def run(root):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.ensemble import RandomForestRegressor

    versions = verify_forest_environment()
    data = json.loads((root / "dataset.json").read_text())
    output = root / "artifacts"
    models = output / "payoffs"
    models.mkdir()
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    files = {}
    for key, meta, (x, y), (xp, _, _) in folds(data):
        if time.time() + 960 >= deadline:
            raise TimeoutError("retrieval reserve reached")
        model = RandomForestRegressor(random_state=meta["seed"], **protocol()["params"])
        model.fit(x, y)
        record = dict(metadata=meta, weights=export(model), predictions=model.predict(xp).tolist())
        path = models / (key + ".json")
        path.write_bytes(canonical(record))
        check_record(json.loads(path.read_bytes()), meta, xp)
        files[path.name] = checksum(path)
        export_artifacts(output)
        print(key, "verified", len(xp), flush=True)
    complete = dict(files=files, dataset=PAYLOAD, protocol=PROTOCOL, source=repository_state(root),
                    source_hash=source_identity(), python=list(sys.version_info[:3]),
                    execution="Colab CPU", versions=versions, development_evaluated=False,
                    retired_test_access=False)
    (output / "completion.json").write_bytes(canonical(complete))
    export_artifacts(output)


if __name__ == "__main__":
    run(Path.cwd())
