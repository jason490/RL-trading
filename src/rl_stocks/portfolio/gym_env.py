"""Gymnasium wrapper that keeps the frozen single-name TradingEnv contract."""

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.environment.trading.env import TradingEnv
from rl_stocks.portfolio.kernel import PortfolioKernel


class PortfolioTradingEnv(TradingEnv):
    """Existing single-name environment with a PortfolioKernel view of state."""

    def __init__(self, episodes, normalizer, names, config=SimulationConfig(), **kwargs):
        super().__init__(episodes, normalizer, names, config, **kwargs)
        self.kernel = PortfolioKernel(self.config)

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.kernel.simulator = self.sim
        return observation, info

    def step(self, action):
        result = super().step(action)
        self.kernel.simulator = self.sim
        return result
