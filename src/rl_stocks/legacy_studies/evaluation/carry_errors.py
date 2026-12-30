"""Separate shared market errors from stock-specific errors in accepted carry forecasts."""

import json

import numpy as np
import pandas as pd

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.evaluation.carry_concentration import EVALUATION, STUDY
from rl_stocks.evaluation.payoff_errors import components
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.inference.bundle import checksum
from rl_stocks.training.supervised.carry_data import folds
from rl_stocks.training.supervised.carry_runner import check_record
from rl_stocks.training.supervised.carry_spec import PAYLOAD, ROOT, protocol


def rank_correlation(keys, forecasts, outcomes, symbols):
    """Daily Spearman correlations for long minus short payoffs with average ranks for ties."""
    def ranks(values):
        spread = values[:, 1] - values[:, 0]
        frame = pd.DataFrame([(k[1], k[0], s) for k, s in zip(keys, spread, strict=True)
                              if k[0] in symbols], columns=["date", "symbol", "spread"])
        table = frame.pivot(index="date", columns="symbol", values="spread")
        if (set(table.columns) != set(symbols) or len(table) != len({k[1] for k in keys})
                or not np.isfinite(table.to_numpy()).all()):
            raise ValueError("complete daily peer groups required")
        return table.rank(axis=1)

    x, y = ranks(forecasts), ranks(outcomes)
    valid = (x.nunique(axis=1) > 1) & (y.nunique(axis=1) > 1)
    if not valid.any():
        raise ValueError("rank correlation undefined on every date")
    corr = x[valid].corrwith(y[valid], axis=1)
    return dict(valid=len(corr), undefined=int((~valid).sum()), positive=int((corr > 0).sum()),
                mean=float(corr.mean()))


def audit():
    path = STUDY / "evaluation.json"
    if checksum(path) != EVALUATION:
        raise ValueError("original carry evaluation required")
    report = json.loads(path.read_bytes())
    root = ROOT / "data/datasets"
    episodes = training_window(read_dataset(root / protocol()["dataset"]), original_panel_only=True)["episodes"]
    stocks = {k for k, e in episodes.items() if e["symbol"] not in UNIVERSE}
    payload = read_dataset(root / PAYLOAD)
    folder = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts/carry"
    cells = {}
    for name, meta, _, (xp, y), _ in folds(payload):
        model = folder / (name + ".json")
        if checksum(model) != report["model_files"][model.name]:
            raise ValueError("accepted model changed")
        forecasts, _ = check_record(json.loads(model.read_bytes()), meta, xp)
        year = str(meta["year"])
        ids = [r[:3] for r in payload["rows"] if r[2][:4] == year]
        if digest(ids) != meta["keys_sha256"]:
            raise ValueError("forecast identities changed")
        keys = [(*r[:4], "flat") for r in payload["rows"] if r[2][:4] == year and r[5] is not None]
        if [list(k[:3]) for k in keys] != ids[:len(y)]:
            raise ValueError("label order changed")
        group = f"{meta['arm']}-{meta['seed']}"
        original = report["cells"][group]["yearly"][year]
        cell = cells.setdefault(group, {}).setdefault(year, {})
        # By construction, full minus incremental is the simulated close liquidation.
        day = forecasts[:len(y), :2] - forecasts[:len(y), 2:]
        day_target = y[:, :2] - y[:, 2:]
        cell["close_liquidation"] = dict(
            stock_ranks=rank_correlation(keys, day, day_target, stocks),
            overnight_forecast_vs_day=rank_correlation(keys, forecasts[:len(y), 2:], day_target, stocks),
            overnight_forecast_vs_full=rank_correlation(keys, forecasts[:len(y), 2:], y[:, :2], stocks))
        for label, columns in (("full", slice(0, 2)), ("overnight", slice(2, 4))):
            target = y[:, columns]
            pred = forecasts[:len(y), columns]
            result = dict(stock_ranks=rank_correlation(keys, pred, target, stocks))
            for source, estimate, prefix in (("model", pred, ""), ("prior", np.array(meta["prior"])[columns], "prior_")):
                errors = estimate - target
                panel = components(keys, errors)
                np.testing.assert_allclose(panel["total"], original[prefix + label + "_sse"], rtol=1e-12, atol=1e-12)
                selected = [j for j, k in enumerate(keys) if k[0] in stocks]
                stock = components([keys[j] for j in selected], errors[selected], panel_size=len(stocks))
                result[source] = dict(panel=panel, stock=stock)
            cell[label] = result
    return dict(evaluation_sha256=EVALUATION, cells=cells, training_performed=False,
                development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "forecast-errors.json",
               (json.dumps(audit(), allow_nan=False, indent=2, sort_keys=True) + "\n").encode())
