"""The forward verification check never trades or consumes later features."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.data.generation.datasets import Normalizer
from rl_stocks.evaluation.shadow_parity import SESSION, check_policy, examples, verify_recipe


def row(day):
    return Bar("ABC", day, day+"T14:30:00Z", day+"T21:00:00Z", day+"T21:15:00Z",
               day+"T21:16:00Z", "synthetic", "synthetic", "1", 100., 101., 99., 100., 1.)


def fixture():
    norm = Normalizer(("feature",), (1.,), (2.,))
    manifest = dict(data_manifest={"universe": ["ABC"]}, feature_schema="daily", names=["feature"],
                    metadata=dict(seed=11, simulation={}), normalizer=asdict(norm))
    bars = [row(day) for day in ("2023-11-29", SESSION, "2024-01-03")]
    episode = dict(symbol="ABC", split="validation", bars=list(map(asdict, bars[:2])),
                   features=[[1.], [3.]], atr=[1., 1.])
    data = dict(manifest=manifest["data_manifest"], names=manifest["names"], schema="daily",
                normalizer=manifest["normalizer"], episodes={"v": episode, "x": {"split": "test"}})
    policy = SimpleNamespace(normalizer=norm, manifest=manifest, predict=Mock(return_value=np.ones(4)))
    return data, bars, policy


def sampled(data, bars, policy):
    with patch("rl_stocks.evaluation.shadow_parity.latest_features",
               return_value={"ABC": ([3.], 1.)}) as assembly:
        samples = examples(data, bars, policy.manifest)
        assembly.assert_called_once_with(bars[:2], policy.manifest, SESSION)
        return samples


def test_training_observation_parity_uses_only_known_inputs():
    data, bars, policy = fixture()
    with patch("rl_stocks.environment.trading.env.TradingEnv.step", side_effect=AssertionError):
        result = check_policy(policy, sampled(data, bars, policy), data["normalizer"])
    assert result["max_feature_error"] == 0.
    assert result["symbols_checked"] == 1 and result["normalization_unchanged"]
    assert policy.predict.call_count == 2
    assert policy.predict.call_args.args[0][0] == 1.


def test_later_data_cannot_replace_missing_validation_and_feature_mismatch_fails():
    data, bars, policy = fixture()
    episode = data["episodes"]["v"]
    episode["features"][1][0] = 2.
    with pytest.raises(AssertionError):
        sampled(data, bars, policy)
    episode["split"] = "test"
    with pytest.raises(ValueError, match="validation example"):
        sampled(data, bars, policy)


def test_wrong_normalizer_and_different_or_nonfinite_actions_rejected():
    data, bars, policy = fixture()
    samples = sampled(data, bars, policy)
    with pytest.raises(ValueError, match="normalizer"):
        check_policy(policy, samples, dict(data["normalizer"], means=(3.,)))
    policy.predict.side_effect = [np.ones(4), np.zeros(4), np.full(4, np.nan)]
    with pytest.raises(AssertionError):
        check_policy(policy, samples, data["normalizer"])
    with pytest.raises(ValueError, match="prediction"):
        check_policy(policy, samples, data["normalizer"])


def test_substituted_bundle_or_review_horizon_rejected():
    arm = dict(seed=11, name="a", family="sac")
    config = dict(arms=[dict(arm, bundle="/saved/model")], snapshot="data", review_sessions=126)
    recipe = dict(arms=[dict(arm, bundle_id="model")], review_sessions=126)
    verify_recipe(config, recipe)
    for modified in [dict(config, review_sessions=2), dict(config, arms=[dict(arm, bundle="other")])]:
        with pytest.raises(ValueError, match="recipe"):
            verify_recipe(modified, recipe)
