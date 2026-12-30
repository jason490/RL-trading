from hashlib import sha256
from pathlib import Path
import unittest

import pytest

from rl_stocks.evaluation.execution_gap import PROTOCOL, protocol
from rl_stocks.evaluation.open_hold_spec import ROOT as OPEN_HOLD_ROOT
from rl_stocks.training.supervised.carry_spec import ROOT as CARRY_ROOT
from rl_stocks.runtime.colab.execution_gap import runtime

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.legacy
class LegacyShimTests(unittest.TestCase):
    def test_old_import_paths_resolve_closed_study_contracts(self):
        self.assertEqual(PROTOCOL, "245fe4e426132dbf413a6f23b2dfcc147fc451ab6bb0a67ba41f19f3775f22a3")
        self.assertEqual(protocol()["dataset"],
                         "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b")
        self.assertEqual(OPEN_HOLD_ROOT, ROOT)
        self.assertEqual(CARRY_ROOT, ROOT)
        self.assertEqual(runtime()["claim"], ".runtime/execution-gap-v2-claim.json")

    def test_shim_file_identity_matches_moved_evaluator(self):
        from rl_stocks.evaluation import sector_diagnostics
        digest = sha256(Path(sector_diagnostics.__file__).read_bytes()).hexdigest()
        self.assertEqual(digest, "43a2ba7d273be1b144e6642a953f10b761230790e9f7a94d9d8686b09bf30bdb")
        self.assertTrue(str(sector_diagnostics.__file__).endswith(
            "legacy_studies/evaluation/sector_diagnostics.py"))
