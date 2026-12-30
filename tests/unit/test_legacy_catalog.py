from pathlib import Path
import unittest

import pytest

from rl_stocks.legacy_studies.catalog import load, resolve

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
class LegacyCatalogTests(unittest.TestCase):
    def test_catalog_records_moved_and_retained_modules(self):
        spec = load()
        self.assertEqual(spec["schema"], "legacy-studies-catalog-v1")
        self.assertEqual(len(spec["moved"]), 283)
        self.assertEqual(len(spec["retained"]), 42)
        row = resolve("rl_stocks.evaluation.execution_gap")
        self.assertEqual(row["new_module"], "rl_stocks.legacy_studies.evaluation.execution_gap")
        self.assertTrue((ROOT / row["new_path"]).is_file())
        self.assertIn("Compatibility import path", (ROOT / row["old_path"]).read_text())
        retained = resolve("src/rl_stocks/training/trpo_smoke.py")
        self.assertEqual(retained["old_path"], retained["new_path"])
