"""Fit only inside the owned Colab CPU worker. Recheck every exported prediction."""

import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.provenance import repository_state, source_identity
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.classifiers import estimator, export, predict
from rl_stocks.training.checkpoint_export import export_artifacts
from rl_stocks.training.supervised.direction_data import PAYLOAD, PROTOCOL, protocol, split


def validate(data):
    if digest(data) != PAYLOAD or data["protocol"] != PROTOCOL:
        raise ValueError("approved training-only direction payload required")
    return data


def folds(data):
    spec = protocol()
    for year in spec["evaluation_years"]:
        for arm in spec["features"]:
            fit, probe, keys, norm = split(data["rows"], year, arm)
            for name, cfg in spec["models"].items():
                for seed in cfg["seeds"]:
                    key = f"{year}-{arm}-{name}-{seed}"
                    yield key, arm, name, seed, fit, probe, keys, norm


def run(root):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu
    from rl_stocks.training.supervised.forest_spec import verify_forest_environment

    require_colab_cpu()
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    versions = verify_forest_environment()
    data = validate(json.loads((root / "dataset.json").read_text()))
    output = root / "artifacts"
    models = output / "classifiers"
    models.mkdir()
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    files = {}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for key, arm, name, seed, (x, y), (xp, _), keys, norm in folds(data):
            if time.time() + 960 >= deadline:
                raise TimeoutError("retrieval reserve reached")
            model = estimator(name, seed)
            model.fit(x, y)
            native = model.predict_proba(xp)
            weights = export(model, name)
            record = dict(name=name, seed=seed, arm=arm, normalizer=norm, weights=weights,
                          probabilities=native.tolist(), probe_keys_sha256=digest(keys),
                          training_rows=len(y), probe_rows=len(xp))
            path = models / (key + ".json")
            path.write_bytes(canonical(record))
            restored = json.loads(path.read_text())
            np.testing.assert_allclose(predict(restored["weights"], name, xp), native,
                                       rtol=0, atol=1e-12)
            files[path.name] = checksum(path)
            if len(files) % 4 == 0:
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
