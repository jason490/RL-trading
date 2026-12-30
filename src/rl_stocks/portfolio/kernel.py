"""NumPy wrapper around the frozen single-name simulator and accounting."""

from rl_stocks.environment.accounting.portfolio import Portfolio
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator


class PortfolioKernel:
    """Replay the current action contract without new execution rules."""

    def __init__(self, config=None):
        self.config = config or SimulationConfig()
        self.simulator = Simulator(self.config)

    @property
    def portfolio(self) -> Portfolio:
        return self.simulator.portfolio

    def reset(self):
        self.simulator = Simulator(self.config)
        return self

    def advance(self, action, previous, bar, atr):
        return self.simulator.advance(action, previous, bar, atr)

    def equity(self, price):
        return self.portfolio.equity(price)
