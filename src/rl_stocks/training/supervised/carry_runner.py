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


def horizon_summary(p):
    forecast, one = summarize(p)
    _, ten = summarize(p[:, :, [2, 3, 0, 1]])
    return forecast, np.stack((one, ten), axis=1)


def check_record(record, meta, xp, *, summary=summarize):
    if canonical(record["metadata"]) != canonical(meta):
        raise ValueError("carry fold or preprocessing mismatch")
    forecast, decisions = summary(predict(record["weights"], xp))
    np.testing.assert_allclose(forecast, np.asarray(record["forecast"]), rtol=0, atol=1e-12, strict=True)
    np.testing.assert_array_equal(decisions, np.asarray(record["decisions"]), strict=True)
    return forecast, decisions


def check_horizons(record, meta, xp):
    return check_record(record, meta, xp, summary=horizon_summary)


def run(root, *, peer_study=False, horizon_study=False, panel_study=False, robust_study=False,
        momentum_study=False, swing_study=False):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits

    summary = summarize
    if sum((horizon_study, peer_study, panel_study, robust_study, momentum_study, swing_study)) > 1:
        raise ValueError("select exactly one study")
    if swing_study:
        from rl_stocks.training.supervised import swing_data, swing_spec
        spec, payload, study = swing_spec.protocol(), swing_spec.PAYLOAD, swing_spec.PROTOCOL
        batches, directory, summary = swing_data.folds, "swing", horizon_summary
    elif momentum_study:
        from rl_stocks.training.supervised import momentum_data, momentum_spec
        spec, payload, study = momentum_spec.protocol(), momentum_spec.PAYLOAD, momentum_spec.PROTOCOL
        batches, directory, summary = momentum_data.folds, "momentum", horizon_summary
    elif robust_study:
        from rl_stocks.models import panel as panel_model
        from rl_stocks.training.supervised import robust, robust_spec
        spec, payload, study = robust_spec.protocol(), robust_spec.PAYLOAD, robust_spec.PROTOCOL
        batches, directory, summary = robust.folds, "robust", panel_model.decisions
    elif panel_study:
        from rl_stocks.models import panel as panel_model
        from rl_stocks.training.supervised import panel
        from sklearn.ensemble import ExtraTreesRegressor
        spec, payload, study = panel.protocol(), panel.PAYLOAD, panel.PROTOCOL
        batches, directory, summary = panel.folds, "panel", panel_model.decisions
    elif horizon_study:
        from rl_stocks.training.supervised import horizon
        spec, payload, study = horizon.protocol(), horizon.PAYLOAD, horizon.PROTOCOL
        batches, directory, summary = horizon.folds, "horizon", horizon_summary
    elif peer_study:
        from rl_stocks.training.supervised import peer
        spec, payload, study, batches, directory = peer.protocol(), peer.PAYLOAD, peer.PROTOCOL, peer.folds, "peer"
    else:
        spec, payload, study, batches, directory = protocol(), PAYLOAD, PROTOCOL, folds, "carry"
    versions = verify_forest_environment()
    data = json.loads((root / "dataset.json").read_bytes())
    output = root / "artifacts"
    models = output / directory
    models.mkdir()
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    files = {}
    with threadpool_limits(limits=1):
        for key, meta, (x, y), (xp, _), samples in batches(data):
            if time.time() + 960 >= deadline:
                raise TimeoutError("retrieval reserve reached")
            weights, native = [], []
            for i, sample in enumerate(samples):
                trees = panel_study and meta["arm"] == "trees"
                if trees:
                    model = ExtraTreesRegressor(**spec["trees"], random_state=1000*meta["seed"] + i)
                else:
                    model = Ridge(alpha=spec["ridge"] * len(sample), solver="cholesky")
                model.fit(x[sample], y[sample])
                if robust_study and meta["arm"] == "huber":
                    initial = np.column_stack((model.intercept_, model.coef_))
                    fitted = robust.fit_huber(x[sample], y[sample], initial, spec)
                    model.intercept_, model.coef_ = fitted[:, 0], fitted[:, 1:]
                if peer_study and meta["arm"] == "peer":
                    model.intercept_ += np.asarray(meta["offsets"][i])
                weights.append(panel_model.export(model) if trees else
                               np.column_stack((model.intercept_, model.coef_)).tolist())
                native.append(model.predict(xp))
            forecast, decisions = summary(np.asarray(native))
            path = models / (key + ".json")
            path.write_bytes(canonical(dict(metadata=meta, weights=weights, forecast=forecast.tolist(),
                                            decisions=decisions.tolist())))
            if panel_study or robust_study:
                panel_model.check(json.loads(path.read_bytes()), meta, xp)
            else:
                check_record(json.loads(path.read_bytes()), meta, xp, summary=summary)
            files[path.name] = checksum(path)
            export_artifacts(output)
            print(key, "verified", len(xp), flush=True)
    complete = dict(files=files, dataset=payload, protocol=study, source=repository_state(root),
                    source_hash=source_identity(), python=list(sys.version_info[:3]),
                    execution="Colab CPU", versions=versions, development_evaluated=False,
                    retired_test_access=False)
    (output / "completion.json").write_bytes(canonical(complete))
    export_artifacts(output)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--peer"], ["--horizon"], ["--panel"], ["--robust"], ["--momentum"], ["--swing"]):
        raise ValueError("unexpected ridge study")
    run(Path.cwd(), peer_study="--peer" in sys.argv, horizon_study="--horizon" in sys.argv,
        panel_study="--panel" in sys.argv, robust_study="--robust" in sys.argv,
        momentum_study="--momentum" in sys.argv, swing_study="--swing" in sys.argv)
