from datetime import date
import unittest

import pytest

from rl_stocks.core.contracts import Request
from rl_stocks.data.providers.synthetic.adapter import SyntheticProvider
from rl_stocks.features.pipeline import FeaturePipeline
from rl_stocks.features.registry.assemble import assemble


def bars():
    return SyntheticProvider().bars(Request(("SPY",), date(2018, 1, 1), date(2020, 1, 1)))


@pytest.mark.unit
class FeaturePipelineTests(unittest.TestCase):
    def test_pipeline_matches_assemble_and_is_prefix_invariant(self):
        series = bars()
        pipeline = FeaturePipeline()
        expected, names = assemble(series)
        actual, actual_names = pipeline.transform(series)
        self.assertEqual(actual_names, names)
        self.assertEqual(actual, expected)
        self.assertTrue(pipeline.prefix_invariant(series[:80]))
        prefix, _ = pipeline.transform(series[:60])
        self.assertEqual(prefix, [row for row in expected if row["bar"] < 60])
