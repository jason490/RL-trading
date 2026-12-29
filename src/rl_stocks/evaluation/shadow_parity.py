"""Reproduce the original flat-account shadow inputs without scoring returns."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from rl_stocks.core.contracts import digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import normalizer_from, read_dataset
from rl_stocks.data.storage.immutable import load
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.environment.trading.env import TradingEnv
from rl_stocks.inference.bundle import FrozenPolicy
from rl_stocks.inference.shadow.features import latest_features
from rl_stocks.inference.shadow.runner import observation


SESSION = "2023-11-30"  # Same row as the October software check, never selected by returns.


def verify_recipe(config, recipe):
    expected = {k: v for k, v in config.items() if k not in ("arms", "snapshot")}
    expected["arms"] = [
        {**{k: a[k] for k in ("family", "seed", "name")}, "bundle_id": Path(a["bundle"]).name}
        for a in config["arms"]
    ]
    if not expected["arms"] or expected != recipe:
        raise ValueError("campaign differs from the frozen recipe")


def examples(data, bars, manifest):
    """Use validation market inputs only. Exclude every later row before assembly."""
    if (manifest["data_manifest"] != data["manifest"] or manifest["names"] != data["names"]
            or manifest["feature_schema"] != data["schema"]
            or manifest["normalizer"] != data["normalizer"]):
        raise ValueError("dataset and bundle contract differ")
    features = latest_features([b for b in bars if b.session <= SESSION], manifest, SESSION)
    samples = []
    for symbol in data["manifest"]["universe"]:
        matches = [(e, i) for e in data["episodes"].values()
                   if e["split"] == "validation" and e["symbol"] == symbol
                   for i, bar in enumerate(e["bars"]) if bar["session"] == SESSION]
        if len(matches) != 1 or matches[0][1] < 1:
            raise ValueError("one validation example with history required per symbol")
        episode, i = matches[0]
        values, atr = features[symbol]
        np.testing.assert_allclose(values, episode["features"][i], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(atr, episode["atr"][i], rtol=1e-10, atol=1e-10)
        # A flat two-row environment suffices. Never advance it or calculate a reward.
        example = {k: episode[k][i-1:i+1] for k in ("bars", "features", "atr")}
        samples.append((dict(example, symbol=symbol, split="validation"), values, atr))
    if not samples:
        raise ValueError("empty shadow universe")
    return samples


def check_policy(policy, samples, normalizer):
    manifest = policy.manifest
    metadata = manifest["metadata"]
    config = SimulationConfig(**metadata["simulation"])
    profile = metadata.get("observation", {}).get("profile", "legacy")
    before = digest(asdict(policy.normalizer))
    if before != digest(normalizer):
        raise ValueError("wrong fitted normalizer")
    actions, errors = {}, []
    for episode, values, atr in samples:
        env = TradingEnv([episode], normalizer_from(normalizer), manifest["names"], config,
                         observation_profile=profile)
        env.reset(seed=metadata["seed"])
        env.i = 1
        obs = observation(policy, values, Simulator(config), episode["bars"][1]["close"], atr)
        np.testing.assert_array_equal(np.asarray(obs, dtype=np.float32), env.observation())
        action = np.asarray(policy.predict(obs))
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("invalid frozen prediction")
        np.testing.assert_array_equal(action, policy.predict(env.observation()))
        actions[episode["symbol"]] = action.tolist()
        errors.append(float(np.max(np.abs(np.asarray(values) - episode["features"][1]))))
        env.close()
    if digest(asdict(policy.normalizer)) != before:
        raise ValueError("normalizer changed during parity check")
    return dict(symbols_checked=len(samples), warmup_validation_session=SESSION,
                max_feature_error=max(errors), exact_training_observation_parity=True,
                finite_frozen_actions=True, repeat_action_equality=True, action_sha256=digest(actions),
                normalization_unchanged=True, normalizer_sha256=before)


def verify(config, recipe, datasets):
    verify_recipe(config, recipe)
    bars, _ = load(config["snapshot"])
    samples, records = {}, []
    for arm in config["arms"]:
        bundle = Path(arm["bundle"])
        manifest = json.loads((bundle/"manifest.json").read_bytes())
        data_manifest = manifest["data_manifest"]
        if (data_manifest["snapshot"] != Path(config["snapshot"]).name
                or manifest["metadata"]["seed"] != arm["seed"]):
            raise ValueError("wrong shadow snapshot or seed")
        feed = data_manifest["provenance"]["capabilities"]["feed"]
        policy = FrozenPolicy(bundle, manifest["feature_schema"], feed)
        dataset = manifest["metadata"]["dataset"]
        if dataset not in samples:
            data = read_dataset(Path(datasets)/dataset)
            samples[dataset] = (examples(data, bars, manifest), data["normalizer"],
                                digest(data["manifest"]))
            del data
        rows, norm, contract = samples[dataset]
        if contract != digest(data_manifest) or norm != manifest["normalizer"]:
            raise ValueError("inconsistent bundle training contract")
        records.append(dict(arm=arm["name"], dataset=dataset, bundle_id=bundle.name,
                            **check_policy(policy, rows, norm)))
    return dict(passed=True, purpose="Software parity on the fixed development row only",
                records=records, recipe_sha256=digest(recipe), snapshot_id=Path(config["snapshot"]).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--recipe", type=Path, default=Path("configs/shadow/forward_validation.json"))
    parser.add_argument("--datasets", type=Path, default=Path("data/datasets"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = verify(json.loads(args.config.read_bytes()), json.loads(args.recipe.read_bytes()),
                   args.datasets)
    write_once(args.output, (json.dumps(value, indent=2, allow_nan=False)+"\n").encode())
    print(json.dumps({"arms": len(value["records"]), "checked": sum(
        row["symbols_checked"] for row in value["records"]), "passed": value["passed"]}))


if __name__ == "__main__":
    main()
