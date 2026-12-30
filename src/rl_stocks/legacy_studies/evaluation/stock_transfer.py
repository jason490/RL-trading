"""Replay two frozen annual ridge ensembles on disjoint stocks in training history."""

import json
from statistics import mean, median

from rl_stocks.core.contracts import UNIVERSE, Bar, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import normalizer_from, read_dataset
from rl_stocks.evaluation import carry_concentration, horizon_requests
from rl_stocks.evaluation.carry import requests
from rl_stocks.evaluation.direction import declining_stock_summary
from rl_stocks.evaluation.direction_classifiers import HOLDING, account, return_history
from rl_stocks.evaluation.training_fit import training_window
from rl_stocks.features.registry.assemble import NAMES
from rl_stocks.inference.bundle import checksum
from rl_stocks.models.carry import predict, summarize
from rl_stocks.training.supervised import carry_data, horizon
from rl_stocks.training.supervised.carry_runner import check_horizons, check_record
from rl_stocks.training.supervised.carry_spec import ROOT

PROTOCOL = "e34a6b417953f00dd1030591eeb6b8bea86313fc23df2aa7921f6ad94d0292b7"
STUDY = ROOT / "results/stock-transfer-2026-12-26"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/stock_transfer.json").read_bytes())
    if digest(spec) != PROTOCOL or any(spec[k] != horizon.protocol()[k] for k in ("dataset", "period", "seeds")):
        raise ValueError("locked transfer protocol required")
    return spec


def panels(data):
    original = training_window(data, original_panel_only=True)["episodes"]
    symbols = {e["symbol"] for e in original.values()}
    extra = {k: e for k, e in data["episodes"].items() if e["split"] == "train" and e["symbol"] not in symbols}
    if (len(symbols) != 26 or not set(UNIVERSE) <= symbols or len(extra) != 85
            or len({e["symbol"] for e in extra.values()}) != 85 or data["names"] != list(NAMES)):
        raise ValueError("disjoint original and transfer panels required")
    return original, extra


def context(rows, original):
    market = {}
    if {r[0] for r in rows} != set(original):
        raise ValueError("unexpected model panel")
    for key, decision, _, _, x, _ in rows:
        if len(x) != len(carry_data.FIELDS) or market.setdefault(decision, x[-6:]) != x[-6:]:
            raise ValueError("inconsistent frozen market inputs")
    return market


def transfer_rows(extra, calendar, market):
    """Carry forward only the original panel context. Skip labels entirely."""
    dates = [(b["session"], b["available_time"]) for b in calendar]
    windows, rows = {}, {}
    for key, episode in extra.items():
        bars = [Bar(**b) for b in episode["bars"]]
        start = next((i for i, b in enumerate(bars) if b.session == dates[0][0]), -1)
        span = slice(start, start + len(dates))
        if (episode["split"] != "train" or start < 20 or dates[-1][0] > "2020-12-02"
                or [(b.session, b.available_time) for b in bars[span]] != dates):
            raise ValueError("complete matched training calendar and warmup required")
        windows[key] = {**episode, **{k: episode[k][span] for k in ("bars", "features", "atr")}}
        for i in range(start, span.stop - 1):
            decision, execution = bars[i].available_time, bars[i+1].available_time
            x = episode["features"][i] + carry_data.components(bars, i) + market[decision]
            rows.setdefault(execution[:4], []).append(((key, decision, execution), x))
    return windows, rows


def forecasts(arm, payload, original, transfer, *, choice=None):
    if arm not in ("one", "daily", "separated") or (arm == "one" and choice is not None):
        raise ValueError("registered transfer arm required")
    one = arm == "one"
    source, module, folder = ((horizon_requests, horizon, "horizon") if one else
                              (carry_concentration, carry_data, "carry"))
    path = source.STUDY / "evaluation.json"
    if checksum(path) != source.EVALUATION or {r[0] for r in payload["rows"]} != set(original):
        raise ValueError("verified original study required")
    report = json.loads(path.read_bytes())
    root = ROOT / "artifacts/colab" / report["session"] / "retrieved/artifacts" / folder
    tables = {}
    for key, meta, _, (xp, _), _ in module.folds(payload):
        if not one and meta["arm"] != arm:
            continue
        file = root / (key + ".json")
        year = str(meta["year"])
        ids = [r[:3] for r in payload["rows"] if r[2][:4] == year]
        if checksum(file) != report["model_files"][file.name] or digest(ids) != meta["keys_sha256"]:
            raise ValueError("model or decision order changed")
        record = json.loads(file.read_bytes())
        decisions = check_horizons(record, meta, xp)[1][:, 0] if one else check_record(record, meta, xp)[1]
        if choice is not None:
            decisions = choice(predict(record["weights"], xp)[:, :, :2])
        table = tables.setdefault(meta["seed"], {})
        table.update(zip(map(tuple, ids), decisions.tolist(), strict=True))
        norm = normalizer_from(record["metadata"]["normalizer"])
        names = NAMES if arm in ("one", "daily") else carry_data.FIELDS
        values = [norm.transform(x[:len(names)], names) for _, x in transfer[year]]
        predictions = predict(record["weights"], values)
        choices = summarize(predictions)[1] if choice is None else choice(predictions[:, :, :2])
        table.update(zip((k for k, _ in transfer[year]), choices.tolist(), strict=True))
    return report, tables


def describe(runs):
    symbols = {}
    for run in runs.values():
        m = run["metrics"]
        h = run["baselines"]["buy_hold"]["metrics"]
        wins = sum(e["realized_pnl"] > 0 for e in run["events"] if e.get("closed", 0) > 0)
        symbols[run["symbol"]] = [m["net_return"], h["net_return"], m["max_drawdown"],
                                  h["max_drawdown"], run["directional"]["short_return_contribution"],
                                  wins, m["exit_fills"]]
    net, hold, dd, hdd, short, wins, exits = zip(*symbols.values())
    excess = [a-b for a, b in zip(net, hold, strict=True)]
    declines = declining_stock_summary(runs, set(symbols) - set(UNIVERSE))
    history = return_history(runs)
    history["columns"] = ["model", "buy_hold"]
    return dict(net=mean(net), holding=mean(hold), median_excess=median(excess),
                drawdown=mean(dd), holding_drawdown=mean(hdd), short=mean(short),
                mean_costs=mean(r["metrics"]["costs"] for r in runs.values()),
                positive=sum(x > 0 for x in net), ahead=sum(x > 0 for x in excess),
                winning_exits=sum(wins), exits=sum(exits), decliners=declines["count"],
                positive_and_short=declines["positive_policy_and_short_pnl_count"],
                history=history, symbols=symbols)


def replay(episodes, table, expected=None):
    sides = requests(episodes, table)
    runs = {k: account(k, e, sides) for k, e in episodes.items()}
    holding = digest({k: r["baselines"]["buy_hold"] for k, r in runs.items()})
    if expected is not None:
        if digest(runs) != expected or holding != HOLDING:
            raise ValueError("reference paths changed")
        return {name: describe({k: r for k, r in runs.items() if (r["symbol"] in UNIVERSE) == etf})
                for name, etf in (("stocks", False), ("etfs", True))}
    return dict(transfer=describe(runs), holding_sha256=holding, paths_sha256=digest(runs))


def audit():
    spec = protocol()
    root = ROOT / "data/datasets"
    original, extra = panels(read_dataset(root / spec["dataset"]))
    calendar = next(iter(original.values()))["bars"]
    if [calendar[1]["session"], calendar[-1]["session"]] != spec["period"]:
        raise ValueError("transfer window changed")
    carry = read_dataset(root / carry_data.PAYLOAD)
    windows, rows = transfer_rows(extra, calendar, context(carry["rows"], original))
    del extra
    cells = {}
    for arm in spec["arms"]:
        payload = carry if arm == "separated" else read_dataset(root / horizon.PAYLOAD)
        report, tables = forecasts(arm, payload, original, rows)
        for seed in spec["seeds"]:
            name = f"{arm}-{seed}"
            table = tables.pop(seed)
            ref = replay(original, {k: v for k, v in table.items() if k[0] in original},
                         report["cells"][name]["paths_sha256"])
            result = replay(windows, {k: v for k, v in table.items() if k[0] not in original})
            cells[name] = {**ref, **result}
            print(name, "verified", flush=True)
    if len({c["holding_sha256"] for c in cells.values()}) != 1:
        raise ValueError("transfer holding paths changed")
    return dict(protocol=PROTOCOL, dataset=spec["dataset"], period=spec["period"],
                references=dict(one=horizon_requests.EVALUATION, separated=carry_concentration.EVALUATION),
                symbol_columns=["net", "holding", "drawdown", "holding_drawdown", "short", "winning_exits", "exits"],
                cells=cells, training_performed=False, development_evaluated=False, retired_test_access=False)


if __name__ == "__main__":
    write_once(STUDY / "transfer.json", (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
