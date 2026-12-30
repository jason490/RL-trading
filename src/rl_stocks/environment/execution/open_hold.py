"""Versioned open-hold simulation contract. The default simulator stays frozen."""

from dataclasses import dataclass
import math

from rl_stocks.environment.execution.simulator import SimulationConfig

SCHEMA = "open-hold-v1"


@dataclass(frozen=True)
class OpenHoldConfig:
    initial_equity: float = 100000.
    fee_bps: float = 1.
    impact_bps: float = 2.
    borrow_rate: float = .03
    max_holding: int = 20
    allow_short: bool = True
    exposure_cap: float = 1.
    holding_limit: bool = False
    age_scale: float = 20.
    schema: str = SCHEMA

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("versioned open-hold config required")
        if self.holding_limit is not False:
            raise ValueError("open-hold contract disables the forced holding exit")
        if self.max_holding != 20 or self.age_scale != 20.:
            raise ValueError("open-hold keeps the declared 20-session age scale")
        if (not math.isfinite(self.initial_equity) or self.initial_equity <= 0
                or not 0 < self.exposure_cap <= 1):
            raise ValueError("invalid simulation limits")
        if not all(math.isfinite(x) and x >= 0 for x in (self.fee_bps, self.impact_bps, self.borrow_rate)):
            raise ValueError("negative costs")


def open_hold_config():
    base = SimulationConfig()
    return OpenHoldConfig(
        initial_equity=base.initial_equity, fee_bps=base.fee_bps, impact_bps=base.impact_bps,
        borrow_rate=base.borrow_rate, allow_short=base.allow_short, exposure_cap=base.exposure_cap)
