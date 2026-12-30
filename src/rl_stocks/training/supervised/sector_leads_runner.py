"""Paired own-market and cross-sector ridge ensembles with portable coefficients."""

from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import canonical
from rl_stocks.features.sectors.lagged import WIDTH
from rl_stocks.training.supervised import sector_leads_spec as study
from rl_stocks.training.supervised.logistic_worker import train
from rl_stocks.training.supervised.sector_leads_data import folds

ARMS = ("own", "full")


def own_columns(target):
    return [*range(WIDTH), *range((target+1)*WIDTH, (target+2)*WIDTH)]


def check_record(record, meta, xp):
    if (set(record) != {"metadata", "weights", "predictions"}
            or canonical(record["metadata"]) != canonical(meta)
            or set(record["weights"]) != set(ARMS) or set(record["predictions"]) != set(ARMS)):
        raise ValueError("complete paired annual records required")
    targets = len(meta["names"])-1
    width = (targets+1)*WIDTH
    if np.shape(xp) != (meta["probe_dates"], width) or not np.isfinite(xp).all():
        raise ValueError("aligned sector observations required")
    result = {}
    for arm in ARMS:
        weights = np.asarray(record["weights"][arm], dtype=float)
        if (weights.shape != (study.protocol()["replicates"], targets, width+1)
                or not np.isfinite(weights).all()):
            raise ValueError("finite ridge ensemble required")
        if arm == "own":
            for k in range(targets):
                excluded = sorted(set(range(width))-set(own_columns(k)))
                if np.any(weights[:, k, np.asarray(excluded, dtype=int)+1]):
                    raise ValueError("other sector leaked into own benchmark")
        w = weights.mean(axis=0)
        scores = xp @ w[:, 1:].T + w[:, 0]
        np.testing.assert_allclose(scores, np.asarray(record["predictions"][arm]), atol=1e-12,
                                   rtol=0., strict=True, equal_nan=False)
        result[arm] = scores
    return result


def fit_record(meta, x, y, xp, samples, params):
    from rl_stocks.training.recurrent_sac_learner import require_colab_cpu

    require_colab_cpu()
    from sklearn.linear_model import Ridge

    weights = {k: [] for k in ARMS}
    native = {k: [] for k in ARMS}
    for ids in samples:
        params_fit = dict(alpha=params["ridge"]*len(ids), solver=params["solver"])
        model = Ridge(**params_fit).fit(x[ids], y[ids])
        native["full"].append(model.predict(xp))
        weights["full"].append(np.column_stack((model.intercept_, model.coef_)).tolist())
        compact = np.zeros((y.shape[1], x.shape[1]+1))
        predictions = []
        for k in range(y.shape[1]):
            cols = own_columns(k)
            model = Ridge(**params_fit).fit(x[ids][:, cols], y[ids, k])
            compact[k, 0] = model.intercept_
            compact[k, np.asarray(cols)+1] = model.coef_
            predictions.append(model.predict(xp[:, cols]))
        native["own"].append(np.column_stack(predictions))
        weights["own"].append(compact.tolist())
    return dict(metadata=meta, weights=weights,
                predictions={k: np.mean(v, axis=0).tolist() for k, v in native.items()})


if __name__ == "__main__":
    train(Path.cwd(), study=study, folds=folds, directory="sector_leads",
          fit_record=fit_record, check_record=check_record)
