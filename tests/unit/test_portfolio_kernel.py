from datetime import date, timedelta
import unittest

import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.portfolio.kernel import PortfolioKernel


def bar(day, close=100.):
    session = str(date(2020, 1, 1) + timedelta(days=day))
    stamp = session + "T21:00:00+00:00"
    return Bar("ABC", session, session + "T14:00:00+00:00", stamp, stamp, stamp,
               "yahoo", "yahoo", "mock", close, close + 1, close - 1, close, 200.)


@pytest.mark.unit
class PortfolioKernelTests(unittest.TestCase):
    def test_kernel_matches_frozen_simulator_fills_and_holding_limit(self):
        kernel = PortfolioKernel()
        simulator = Simulator()
        previous = bar(0)
        kernel_row = simulator_row = None
        for day in range(1, 21):
            current = bar(day, close=100. + day)
            kernel_row = kernel.advance((1., 1., 1., 1.), previous, current, 2.)
            simulator_row = simulator.advance((1., 1., 1., 1.), previous, current, 2.)
            previous = current
        self.assertEqual(kernel_row, simulator_row)
        self.assertEqual(kernel.portfolio.events, simulator.portfolio.events)
        self.assertEqual(kernel_row["quantity"], 0)
        self.assertEqual(SimulationConfig().max_holding, 20)
        with self.assertRaises(ValueError):
            SimulationConfig(max_holding=21)
