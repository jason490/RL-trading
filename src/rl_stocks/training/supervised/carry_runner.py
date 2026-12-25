"""Train and export date-block ridge ensembles in an owned Colab CPU runtime."""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.core.provenance import repository_state, source_identity
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.carry import predict, summarize
from rl_stocks.training.checkpoint_export import export_artifacts
from rl_stocks.training.supervised.carry_data import folds
from rl_stocks.training.supervised.carry_spec import PAYLOAD, PROTOCOL, protocol
from rl_stocks.training.supervised.forest_spec import verify_forest_environment


def check_record(record, meta, xp):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("carry fold or preprocessing mismatch")
    forecast, decisions = summarize(predict(record["weights"], xp))
    np.testing.assert_allclose(forecast, np.asarray(record["forecast"]), rtol=0, atol=1e-12, strict=True)
    np.testing.assert_array_equal(decisions, np.asarray(record["decisions"]), strict=True)
    return forecast, decisions


def run(root):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits

    spec = protocol()
    versions = verify_forest_environment()
    data = json.loads((root / "dataset.json").read_bytes())
    output = root / "artifacts"
    models = output / "carry"
    models.mkdir()
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    files = {}
    with threadpool_limits(limits=1):
        for key, meta, (x, y), (xp, _), samples in folds(data):
            if time.time() + 960 >= deadline:
                raise TimeoutError("retrieval reserve reached")
            weights, native = [], []
            for sample in samples:
                model = Ridge(alpha=spec["ridge"] * len(sample), solver="cholesky")
                model.fit(x[sample], y[sample])
                weights.append(np.column_stack((model.intercept_, model.coef_)).tolist())
                native.append(model.predict(xp))
            forecast, decisions = summarize(np.asarray(native))
            path = models / (key + ".json")
            path.write_bytes(canonical(dict(metadata=meta, weights=weights, forecast=forecast.tolist(),
                                            decisions=decisions.tolist())))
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
