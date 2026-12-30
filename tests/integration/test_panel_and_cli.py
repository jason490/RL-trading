from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pytest

from rl_stocks.core.contracts import Request
from rl_stocks.data.generation.datasets import generate, read_dataset
from rl_stocks.data.panel_store import build_panel, read_panel
from rl_stocks.data.providers.synthetic.adapter import SyntheticProvider
from rl_stocks.data.storage.immutable import put
from rl_stocks.data.validation.bars import coverage
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.portfolio.gym_env import PortfolioTradingEnv
from rl_stocks.runtime.cli import main as cli_main
from rl_stocks.data.generation.datasets import normalizer_from


@pytest.mark.integration
class PanelAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        request = Request()
        bars = SyntheticProvider().bars(request)
        provenance = {"coverage": coverage(bars, request), "dividends_verified": True,
                      "capabilities": {"feed": "synthetic"}}
        snapshot = put(cls.root / "raw", bars, provenance)
        cls.dataset_path = generate(snapshot, cls.root / "datasets", allow_unverified=True,
                                    include_test=False)
        cls.dataset = read_dataset(cls.dataset_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_panel_round_trip_matches_dataset_bars_and_features(self):
        destination = build_panel(self.dataset_path, self.root / "panels")
        manifest, arrays, table = read_panel(destination)
        self.assertEqual(manifest["source_dataset"], self.dataset_path.name)
        self.assertEqual(manifest["schema"], "panel-dataset-v2")
        self.assertTrue(manifest["retired_test_closed"])
        self.assertEqual(arrays["prices"].shape[1], len(manifest["symbols"]))
        self.assertEqual(arrays["features"].shape[2], len(self.dataset["names"]))
        self.assertTrue(np.all(arrays["cash_rate"] == 0))
        episode = next(iter(self.dataset["episodes"].values()))
        symbol = episode["symbol"]
        session = episode["bars"][0]["session"]
        t = manifest["sessions"].index(session)
        n = manifest["symbols"].index(symbol)
        self.assertTrue(arrays["masks"][t, n, 0])
        np.testing.assert_allclose(arrays["prices"][t, n, 3], episode["bars"][0]["close"])
        np.testing.assert_allclose(arrays["features"][t, n], episode["features"][0], rtol=0, atol=1e-6)
        self.assertGreater(table.num_rows, 0)
        self.assertEqual(self.dataset_path.joinpath("dataset.json").is_file(), True)

    def test_gym_wrapper_keeps_frozen_action_and_holding_contract(self):
        episode = next(e for e in self.dataset["episodes"].values() if e["split"] == "train")
        env = PortfolioTradingEnv([episode], normalizer_from(self.dataset["normalizer"]),
                                  self.dataset["names"])
        observation, info = env.reset(seed=11, options={"episode": 0})
        self.assertEqual(env.action_space.shape, (4,))
        self.assertEqual(SimulationConfig().max_holding, 20)
        observation, reward, terminated, truncated, info = env.step([1., 1., 1., 1.])
        self.assertTrue(np.isfinite(observation).all())
        self.assertIn("equity", info)
        self.assertIs(env.kernel.simulator, env.sim)

    def test_cli_diagnose_shadow_and_backtest(self):
        cli_main(["diagnose"])
        cli_main(["shadow"])
        cli_main(["backtest", str(self.dataset_path), "--split", "train"])
        with self.assertRaises(ValueError):
            cli_main(["backtest", str(self.dataset_path), "--split", "test"])
