"""Seeded PPO training under the versioned open-hold contract."""

from pathlib import Path
import random

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check

from rl_stocks.data.generation.datasets import normalizer_from
from rl_stocks.environment.execution.open_hold import open_hold_config
from rl_stocks.environment.trading.env import TradingEnv
from rl_stocks.rl.registry.factory import create
from rl_stocks.training.supervised.open_hold import original_episodes

from rl_stocks.evaluation.open_hold_spec import CHECKPOINTS


def train(data, output, *, seed=11):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = open_hold_config()
    episodes = list(original_episodes(data, "train").values())
    env = TradingEnv(episodes, normalizer_from(data["normalizer"]), data["names"],
                     config, random_start=True, episode_steps=512)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    gym_check(env, skip_render_check=True)
    sb3_check(env)
    model = create("ppo", env, seed=seed, device="cpu")
    previous = 0
    saved = {}
    for steps in CHECKPOINTS:
        model.learn(total_timesteps=steps - previous, reset_num_timesteps=previous == 0)
        path = output / f"ppo-{seed}-{steps}.zip"
        model.save(path)
        saved[steps] = str(path)
        previous = steps
        print("ppo", seed, steps, flush=True)
    return saved
