"""Train the paired risk models on a verified Colab CPU and export numeric weights."""

import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.core.provenance import repository_state, source_identity
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.downside import positions, predict
from rl_stocks.training.checkpoint_export import export_artifacts
from rl_stocks.training.supervised.downside_data import folds
from rl_stocks.training.supervised.downside_spec import PAYLOAD, PROTOCOL, protocol
from rl_stocks.training.supervised.forest_spec import verify_forest_environment


def check_record(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("risk fold identity or preprocessing mismatch")
    p = predict(record["weights"], xp)
    native = np.asarray(record["predictions"])
    np.testing.assert_allclose(p, native, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(positions(p), positions(native))
    return p


def run(root):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    spec = protocol()
    versions = verify_forest_environment()
    data = json.loads((root / "dataset.json").read_bytes())
    output = root / "artifacts"
    models = output / "downside"
    models.mkdir()
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    files = {}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for key, meta, (x, y), (xp, _), samples in folds(data):
            if time.time() + 960 >= deadline:
                raise TimeoutError("retrieval reserve reached")
            weights, native = [], []
            for sample in samples:
                pair, probabilities = [], []
                for side in range(2):
                    m = LogisticRegression(**spec["params"])
                    m.fit(x[sample], y[sample, side])
                    if list(m.classes_) != [0, 1]:
                        raise ValueError("both loss classes required")
                    pair.append([float(m.intercept_[0]), *m.coef_[0].tolist()])
                    probabilities.append(m.predict_proba(xp)[:, 1])
                weights.append(pair)
                native.append(np.column_stack(probabilities))
            path = models / (key + ".json")
            path.write_bytes(canonical(dict(metadata=meta, weights=weights,
                                            predictions=np.mean(native, axis=0).tolist())))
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
