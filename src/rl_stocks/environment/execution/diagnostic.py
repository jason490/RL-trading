"""Versioned diagnostic execution variants. The default simulator stays frozen."""

from dataclasses import dataclass
import math

from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator

SCHEMA = "execution-gap-v1"
UNBOUNDED_HOLDING = 10**9


@dataclass(frozen=True)
class ExecutionGapConfig:
    initial_equity: float = 100000.
    fee_bps: float = 1.
    impact_bps: float = 2.
    borrow_rate: float = .03
    max_holding: int = 20
    allow_short: bool = True
    exposure_cap: float = 1.
    holding_limit: bool = True
    target_zones: bool = True
    schema: str = SCHEMA

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("versioned execution-gap config required")
        if type(self.holding_limit) is not bool or type(self.target_zones) is not bool:
            raise ValueError("explicit diagnostic switches required")
        if (not math.isfinite(self.initial_equity) or self.initial_equity <= 0
                or not 0 < self.exposure_cap <= 1):
            raise ValueError("invalid simulation limits")
        if self.holding_limit:
            if not 1 <= self.max_holding <= 20:
                raise ValueError("invalid simulation limits")
        elif self.max_holding != UNBOUNDED_HOLDING:
            raise ValueError("disabled holding limit requires the diagnostic horizon")
        if not all(math.isfinite(x) and x >= 0 for x in (self.fee_bps, self.impact_bps, self.borrow_rate)):
            raise ValueError("negative costs")


def diagnostic_config(*, holding_limit=True, target_zones=True):
    base = SimulationConfig()
    return ExecutionGapConfig(
        initial_equity=base.initial_equity, fee_bps=base.fee_bps, impact_bps=base.impact_bps,
        borrow_rate=base.borrow_rate, allow_short=base.allow_short, exposure_cap=base.exposure_cap,
        holding_limit=holding_limit, target_zones=target_zones,
        max_holding=base.max_holding if holding_limit else UNBOUNDED_HOLDING)


class ExecutionGapSimulator(Simulator):
    def protect(self, bar, gap_only=False):
        if getattr(self.config, "target_zones", True):
            return super().protect(bar, gap_only)
        p = self.portfolio
        if not p.quantity or self.protection is None:
            return False
        stop, _, _ = self.protection
        long = p.quantity > 0
        stop_hit = (bar.open <= stop if long else bar.open >= stop) if gap_only else (
            bar.low <= stop if long else bar.high >= stop)
        if stop_hit:
            price = min(bar.open, stop) if long else max(bar.open, stop)
            self.trade(0, price, bar.open_time if gap_only else bar.event_time, "stop")
            return True
        return False
