"""Shared Colab-only two-side bootstrap and native prediction export."""

import json
import os
import sys
import time
import warnings

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.core.provenance import repository_state, source_identity
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.checkpoint_export import export_artifacts
from rl_stocks.training.supervised.forest_spec import verify_forest_environment


def train(root, *, study, folds, directory, check_record, encode=None, classes=None, fit_record=None):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    spec = study.protocol()
    versions = verify_forest_environment()
    data = json.loads((root / "dataset.json").read_bytes())
    output = root / "artifacts"
    models = output / directory
    models.mkdir()
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    files = {}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for key, meta, (x, y), (xp, _), samples in folds(data):
            if time.time() + 960 >= deadline:
                raise TimeoutError("retrieval reserve reached")
            if fit_record is None:
                record = fit_logistic(x, y, xp, samples, spec["params"], classes, meta, encode)
            else:
                record = fit_record(meta, x, y, xp, samples, spec["params"])
            path = models / (key + ".json")
            path.write_bytes(canonical(record))
            check_record(json.loads(path.read_bytes()), meta, xp)
            files[path.name] = checksum(path)
            export_artifacts(output)
            print(key, "verified", len(xp), flush=True)
    complete = dict(files=files, dataset=study.PAYLOAD, protocol=study.PROTOCOL, source=repository_state(root),
                    source_hash=source_identity(), python=list(sys.version_info[:3]),
                    execution="Colab CPU", versions=versions, development_evaluated=False,
                    retired_test_access=False)
    (output / "completion.json").write_bytes(canonical(complete))
    export_artifacts(output)


def fit_logistic(x, y, xp, samples, params, classes, meta, encode):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.linear_model import LogisticRegression

    weights, native = [], []
    for sample in samples:
        pair, probabilities = [], []
        for side in range(2):
            m = LogisticRegression(**params)
            m.fit(x[sample], y[sample, side])
            if list(m.classes_) != list(range(classes)):
                raise ValueError("complete ordered payoff classes required")
            pair.append(np.column_stack([m.intercept_, m.coef_]).tolist())
            probabilities.append(m.predict_proba(xp))
        weights.append(pair)
        native.append(np.stack(probabilities, axis=1))
    return encode(meta, np.asarray(weights), np.asarray(native))
