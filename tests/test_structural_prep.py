import json
from pathlib import Path
import unittest

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.structural_prep import (
    REGISTRY_PATH, ROOT, freeze, study_rows, verify_freeze)
from rl_stocks.inference.bundle import checksum
from rl_stocks.legacy_studies.catalog import resolve
from rl_stocks.models.policy_trees import fit_tree
from rl_stocks.runtime.colab.guard import require_colab_cpu


PINNED = (
    "src/rl_stocks/training/recurrent_sac_learner.py",
    "src/rl_stocks/training/recurrent_loop.py",
    "src/rl_stocks/training/recurrent_comparison_worker.py",
    "src/rl_stocks/training/supervised/boosting_runner.py",
)
UNPINNED = (
    "src/rl_stocks/models/policy_trees.py",
    "src/rl_stocks/training/supervised/logistic_worker.py",
    "src/rl_stocks/training/supervised/policy_trees_runner.py",
    "src/rl_stocks/training/task_smoke_worker.py",
    "src/rl_stocks/training/trpo_smoke.py",
)


class StructuralPrepTests(unittest.TestCase):
    def test_freeze_pins_current_simulator_dataset_and_protocols(self):
        spec = verify_freeze()
        self.assertEqual(spec["schema"], "structural-prep-freeze-v1")
        self.assertEqual(SimulationConfig().max_holding, 20)
        with self.assertRaises(ValueError):
            SimulationConfig(max_holding=21)
        self.assertEqual(spec["dataset"]["hash"],
                         "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b")
        self.assertEqual(spec["research_protocol"]["seeds"], [11, 23, 37])
        self.assertEqual(spec["research_protocol"]["screening"], ["2018-01-02", "2020-12-02"])
        self.assertEqual(spec["research_protocol"]["development_exploratory"],
                         ["2021-01-04", "2023-11-30"])
        self.assertTrue(spec["research_protocol"]["retired_test_closed"])
        self.assertEqual(checksum(ROOT / spec["protocols"]["open_hold_compare"]["path"]),
                         "35e9c6c61f69460fdf8e66e06310496296ba41b8cfd74f91a865dd2259e543dc")
        self.assertEqual(checksum(ROOT / spec["protocols"]["execution_gap"]["path"]),
                         "245fe4e426132dbf413a6f23b2dfcc147fc451ab6bb0a67ba41f19f3775f22a3")
        self.assertEqual(checksum(ROOT / spec["protocols"]["expanded_transfer"]["path"]),
                         "a7e9154410b1dead5bf091cff9a590f03d69742ebee4fdca8b4a3362e0e46c1e")
        self.assertIn("not a new research hypothesis", spec["purpose"])

    def test_registry_covers_every_results_directory_without_promotion(self):
        verify_freeze()
        expected = study_rows()
        recorded = [json.loads(line) for line in REGISTRY_PATH.read_text().splitlines() if line]
        directories = sorted(path.name for path in (ROOT / "results").iterdir() if path.is_dir())
        self.assertEqual([row["id"] for row in recorded], directories)
        self.assertEqual(recorded, expected)
        self.assertEqual(len(recorded), 158)
        ids = {row["id"] for row in recorded}
        for name in ("leave-long-interaction-2026-12-31", "leave-long-2026-12-31", "short-permission-2026-12-31", "latest-year-observation-2026-12-31", "hold-switch-2026-12-31", "current-year-observation-2026-12-31", "spy-context-2026-12-31",
                     "drawdown-exposure-2026-12-31", "post-rewrite-docs-2026-12-30",
                     "structural-rewrite-2026-12-30", "open-hold-compare-2026-12-30",
                     "execution-gap-2026-12-30", "expanded-transfer-2026-12-30",
                     "expanded-baseline-ppo-2026-10-14", "model-review-2026-10-26"):
            self.assertIn(name, ids)
        self.assertTrue(all(row["promotion"] is False for row in recorded))
        open_hold = next(row for row in recorded if row["id"] == "open-hold-compare-2026-12-30")
        self.assertEqual(open_hold["protocol_sha256"],
                         "35e9c6c61f69460fdf8e66e06310496296ba41b8cfd74f91a865dd2259e543dc")
        self.assertEqual(open_hold["dataset"],
                         "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b")
        self.assertEqual(open_hold["status"], "closed")
        self.assertFalse(next(row for row in recorded
                              if row["id"] == "expanded-baseline-ppo-2026-10-14")["has_readme"])
        self.assertFalse(next(row for row in recorded
                              if row["id"] == "model-review-2026-10-26")["has_readme"])

    def test_colab_guard_is_runtime_owned_and_fitting_stays_closed_locally(self):
        spec = freeze()
        self.assertEqual(spec["pinned_colab_imports"], list(PINNED))
        with self.assertRaisesRegex(RuntimeError, "Colab"):
            require_colab_cpu()
        with self.assertRaisesRegex(RuntimeError, "Colab"):
            fit_tree(None, None, None, None, None)
        policy_trees = (ROOT / "src/rl_stocks/models/policy_trees.py").read_text()
        self.assertIn("rl_stocks.runtime.colab.guard", policy_trees)
        self.assertNotIn("recurrent_sac_learner", policy_trees)
        for path in UNPINNED:
            current = resolve(path)["new_path"] if path != "src/rl_stocks/models/policy_trees.py" else path
            text = (ROOT / current).read_text()
            self.assertIn("rl_stocks.runtime.colab.guard", text)
            self.assertNotIn("from rl_stocks.training.recurrent_sac_learner import require_colab_cpu",
                             text)
        for path in PINNED:
            text = (ROOT / path).read_text()
            self.assertIn("require_colab_cpu", text)
            if path != "src/rl_stocks/training/recurrent_sac_learner.py":
                self.assertIn("rl_stocks.training.recurrent_sac_learner", text)


if __name__ == "__main__":
    unittest.main()
