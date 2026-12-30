from pathlib import Path
import ast
import unittest

import pytest

from rl_stocks.legacy_studies.catalog import load

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/rl_stocks"
PINNED = {
    "training/recurrent_sac_learner.py",
    "training/recurrent_loop.py",
    "training/recurrent_comparison_worker.py",
    "training/supervised/boosting_runner.py",
}


def _shim_paths():
    return {row["old_path"].removeprefix("src/rl_stocks/") for row in load()["moved"]}


def _imports(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


@pytest.mark.unit
class ImportBoundaryTests(unittest.TestCase):
    def test_platform_modules_do_not_import_legacy_studies(self):
        shims = _shim_paths()
        offenders = []
        for path in sorted(SRC.rglob("*.py")):
            relative = str(path.relative_to(SRC))
            if relative.startswith("legacy_studies/") or relative in shims:
                continue
            if any(name == "rl_stocks.legacy_studies" or name.startswith("rl_stocks.legacy_studies.")
                   for name in _imports(path)):
                offenders.append(relative)
        self.assertEqual(offenders, [])

    def test_models_do_not_import_colab_guards_except_policy_trees(self):
        for path in sorted((SRC / "models").glob("*.py")):
            text = path.read_text()
            relative = str(path.relative_to(SRC))
            self.assertNotIn("recurrent_sac_learner", text)
            if relative == "models/policy_trees.py":
                self.assertIn("rl_stocks.runtime.colab.guard", text)
            else:
                self.assertNotIn("require_colab_cpu", text)
                self.assertNotIn("runtime.colab", text)

    def test_pinned_colab_imports_stay_on_original_paths(self):
        for relative in PINNED:
            text = (SRC / relative).read_text()
            self.assertIn("require_colab_cpu", text)
            self.assertNotIn("Compatibility import path", text)
