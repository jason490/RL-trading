"""Sensitivity of three frozen combined SAC policies to the identities of sector ETFs."""

import argparse
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.data.universe.config import SECTORS
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.environment.observations.state import portfolio_state
from rl_stocks.evaluation.sector_diagnostics import OUTPUT, PROTOCOL, RECIPE, ROOT, protocol
from rl_stocks.evaluation.shadow_parity import verify_recipe
from rl_stocks.inference.bundle import FrozenPolicy, checksum
from rl_stocks.inference.shadow.runner import observation

FIELDS = ("ready", "return_20", "relative_20", "relative_60", "rank_20")
NAMES = [f"sector_{s}_{f}" for s in SECTORS for f in FIELDS]
START = "2019-01-01"
END = "2020-12-02"


def train_inputs(data):
    """Check common observations, requiring every sector. Never load episode outcomes."""
    sector = data["manifest"]["sector_rotation"]
    if (sector["issuer_labels_in_observation"] or sector["benchmark"] != "SPY"
            or data["names"][-len(NAMES):] != NAMES or len(data["names"]) != 88):
        raise ValueError("frozen sector block order required")
    by_date = {}
    symbols = sorted(data["manifest"]["universe"])
    for e in data["episodes"].values():
        if e["split"] != "train":
            continue
        for bar, x in zip(e["bars"], e["features"], strict=True):
            day = bar["session"]
            if not START <= day <= END:
                continue
            if (bar["symbol"] != e["symbol"] or e["symbol"] in by_date.get(day, {})
                    or len(x) != len(data["names"]) or not np.isfinite(x).all()):
                raise ValueError("unique, finite observations required")
            by_date.setdefault(day, {})[e["symbol"]] = x
    rows, used = [], []
    for day, block in sorted(by_date.items()):
        if sorted(block) != symbols:
            raise ValueError("unmatched universe")
        tail = np.asarray([block[s][-len(NAMES):] for s in symbols])
        if not np.all(tail == tail[0]):
            raise ValueError("sector context must be shared")
        ready = tail[0, ::len(FIELDS)]
        if not np.isin(ready, (0., 1.)).all():
            raise ValueError("invalid sector availability mask")
        if ready.all():
            used.append(day)
            rows.extend(block[s] for s in symbols)
    if not used:
        raise ValueError("no complete training observations")
    return np.asarray(rows, dtype=float), dict(symbols=symbols, dates=len(used), start=used[0],
                                               end=used[-1], omitted_dates=len(by_date)-len(used),
                                               calendar_sha256=digest(used), rows=len(rows))


def swap(x, a, b):
    if a == b or min(a, b) < 0 or max(a, b) >= len(SECTORS) or x.ndim != 2 or x.shape[1] != 88:
        raise ValueError("two distinct sector blocks required")
    result = np.array(x, copy=True, order="C")
    blocks = result[:, -len(NAMES):].reshape(len(x), len(SECTORS), len(FIELDS))
    blocks[:, [a, b]] = blocks[:, [b, a]]
    return result


def compare(base, changed, other, joint):
    if (base.ndim != 2 or not len(base) or base.shape[1] != 4 or any(
            row.shape != base.shape or not np.isfinite(row).all() or np.max(np.abs(row)) > 1.
            for row in (base, changed, other, joint))):
        raise ValueError("paired bounded predictions required")
    delta = np.abs(base - changed)
    # Difference in differences across disjoint sector exchanges. This measures
    # non-additivity of the complete policy including its bounded output layer.
    interaction = np.abs((joint[:, 0] - other[:, 0]) - (changed[:, 0] - base[:, 0]))
    return dict(mean_shift_pp=float(100 * delta[:, 0].mean()),
                median_shift_pp=float(100 * np.median(delta[:, 0])),
                sign_flips=int(np.sum(base[:, 0]*changed[:, 0] < 0.)),
                movement_over_10pp=int(np.sum(delta[:, 0] > .1)),
                mean_protective_action_shift=delta[:, 1:].mean(axis=0).tolist(),
                nonadditive_shift_pp=float(100 * interaction.mean()))


def batch(policy, features):
    """Use only standard SAC with unrestricted actions and the default flat account."""
    meta = policy.manifest["metadata"]
    if (meta["algorithm"] != "sac" or policy.exposure_execution != "unrestricted"
            or policy.observation_profile != "legacy" or policy.crossq_geometry is not None
            or set(policy.manifest["normalizer"]) != {"means", "scales", "names"}):
        raise ValueError("plain frozen SAC contract required")
    norm = policy.normalizer
    sim = Simulator(SimulationConfig(**meta["simulation"]))
    state = portfolio_state(sim, 100., None, "legacy")
    values = (features - norm.means) / norm.scales
    obs = np.column_stack((values, np.tile(state, (len(features), 1)))).astype(np.float32)
    if not np.isfinite(obs).all() or obs.shape[1] != policy.observation_size:
        raise ValueError("invalid observation")
    result = np.asarray(policy._model.predict(obs, deterministic=True)[0], dtype=float)
    for i in (0, len(obs)//2, len(obs)-1):
        reference = observation(policy, features[i], sim, 100.)
        np.testing.assert_array_equal(np.asarray(reference, dtype=np.float32), obs[i])
        np.testing.assert_allclose(result[i], policy.predict(reference), atol=3e-5, rtol=0.)
    return result


def probe(policy, features, proxies):
    before = digest(asdict(policy.normalizer))
    base = batch(policy, features)
    named = [proxies[s] for s in SECTORS]
    pairs = list(combinations(range(len(SECTORS)), 2))
    predictions = {p: batch(policy, swap(features, *p)) for p in pairs}
    diagnostics = {}
    for a, b in pairs:
        # Cycle the second, disjoint pair deterministically. No performance selection.
        remaining = [(b+i) % len(SECTORS) for i in range(1, len(SECTORS))
                     if (b+i) % len(SECTORS) != a]
        c, d = sorted(remaining[:2])
        changed = swap(features, a, b)
        np.testing.assert_array_equal(swap(changed, a, b), features)
        joint = batch(policy, swap(changed, c, d))
        stats = compare(base, predictions[a, b], predictions[c, d], joint)
        diagnostics[f"{named[a]}-{named[b]}"] = dict(stats, paired_with=f"{named[c]}-{named[d]}")
    np.testing.assert_array_equal(batch(policy, swap(swap(features, 0, 1), 0, 1)), base)
    if digest(asdict(policy.normalizer)) != before:
        raise ValueError("normalizer changed")
    return dict(selected_step=policy.manifest["metadata"]["selected_step"], normalizer_sha256=before,
                unchanged_control=True, pairs=diagnostics, baseline_short=int(np.sum(base[:, 0] < 0)))


def audit(config):
    spec = protocol()
    verify_recipe(config, json.loads(RECIPE.read_bytes()))
    cells, contract = {}, None
    for arm in config["arms"]:
        if arm["family"] != "combined-sac":
            continue
        path = Path(arm["bundle"])
        manifest = json.loads((path/"manifest.json").read_bytes())
        feed = manifest["data_manifest"]["provenance"]["capabilities"]["feed"]
        policy = FrozenPolicy(path, manifest["feature_schema"], feed)
        dataset = manifest["metadata"]["dataset"]
        key = (dataset, digest(manifest["data_manifest"]), digest(manifest["normalizer"]))
        if contract is None:
            data = read_dataset(ROOT / "data/datasets" / dataset)
            contract = (dataset, digest(data["manifest"]), digest(data["normalizer"]))
            inputs, coverage = train_inputs(data)
            proxies = data["manifest"]["sector_rotation"]["proxies"]
            del data
        if (contract != key or policy.manifest["metadata"]["seed"] != arm["seed"]
                or manifest["names"] != list(policy.normalizer.names)):
            raise ValueError("unaligned policy inputs")
        cells[arm["seed"]] = dict(probe(policy, inputs, proxies), bundle_id=path.name)
        print(arm["name"], "verified", flush=True)
    if sorted(cells) != spec["seeds"]:
        raise ValueError("three frozen combined SAC policies required")
    return dict(protocol=PROTOCOL, dataset=contract[0], coverage=coverage, cells=cells,
                evaluation_sha256=checksum(__file__), training_performed=False,
                retired_test_access=False, performance_promotion=False, simulated_returns=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT/"probe.json")
    args = parser.parse_args()
    result = audit(json.loads(args.config.read_bytes()))
    write_once(args.output, (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
