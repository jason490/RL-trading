from dataclasses import replace
from datetime import date, timedelta

import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.environment.execution.diagnostic import (
    UNBOUNDED_HOLDING, ExecutionGapSimulator, diagnostic_config)
from rl_stocks.environment.execution.simulator import SimulationConfig, Simulator
from rl_stocks.evaluation.execution_gap import ACTION, decide, protocol


def bar(day, op=100., high=101., low=99., close=100.):
    session = str(date(2020, 1, 1) + timedelta(days=day))
    stamp = session + "T21:00:00+00:00"
    return Bar("ABC", session, session + "T14:00:00+00:00", stamp, stamp, stamp,
               "yahoo", "yahoo", "mock", op, high, low, close, 200.)


def test_default_simulator_still_rejects_a_longer_holding_limit():
    assert SimulationConfig().max_holding == 20
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)
    with pytest.raises(ValueError, match="simulation limits"):
        diagnostic_config().__class__(holding_limit=True, max_holding=21)


def test_disabled_holding_limit_keeps_the_always_long_request_invested():
    config = diagnostic_config(holding_limit=False)
    assert config.max_holding == UNBOUNDED_HOLDING
    sim = ExecutionGapSimulator(config)
    previous = bar(0)
    for day in range(1, 25):
        current = bar(day)
        row = sim.advance(ACTION, previous, current, 2.)
        previous = current
    assert row["quantity"] > 0
    assert all(event["reason"] != "holding_limit" for event in sim.portfolio.events)


def test_disabled_target_zones_still_honor_stops():
    sim = ExecutionGapSimulator(diagnostic_config(target_zones=False))
    sim.advance(ACTION, bar(0), bar(1, high=120., low=99., close=110.), 2.)
    assert sim.portfolio.quantity > 0
    assert all(event["reason"] not in {"target_near", "target_far"} for event in sim.portfolio.events)
    stopped = ExecutionGapSimulator(diagnostic_config(target_zones=False))
    stopped.advance(ACTION, bar(0), bar(1), 2.)
    stopped.protect(bar(2, op=80., high=81., low=79., close=80.))
    assert stopped.portfolio.quantity == 0
    assert stopped.portfolio.events[-1]["reason"] == "stop"


def test_current_variant_matches_the_frozen_default_path():
    left, right = Simulator(), ExecutionGapSimulator(diagnostic_config())
    previous = bar(0)
    for day in range(1, 8):
        current = bar(day, high=108. if day == 4 else 101., low=90. if day == 6 else 99.)
        a = left.advance(ACTION, previous, current, 2.)
        b = right.advance(ACTION, previous, current, 2.)
        assert a["equity"] == b["equity"] and a["quantity"] == b["quantity"]
        previous = current


def test_protocol_hash_and_frozen_default_simulator():
    spec = protocol()
    assert spec["action"] == [1.0, 1.0, 1.0, 1.0]
    assert spec["arms"] == ["holding", "current", "no_holding_limit", "no_target_zones", "neither"]
    assert spec["training"] == ["2018-01-02", "2020-12-02"]
    assert spec["development"] == ["2021-01-04", "2023-11-30"]
    assert SimulationConfig().max_holding == 20


def test_decision_uses_training_only_and_the_declared_gap_share():
    spec = dict(match_tolerance_pp=2.0, gap_share=0.5)
    def cell(net, holding=50., drawdown=-20., holding_drawdown=-20.):
        row = dict(net=net, holding=holding, drawdown=drawdown, holding_drawdown=holding_drawdown)
        return dict(groups={group: dict(row) for group in ("stocks", "etfs", "all")})
    matched = {"training": {"current": cell(49.), "no_holding_limit": cell(49.),
                            "no_target_zones": cell(49.), "neither": cell(49.)}}
    assert decide(matched, spec)["next_study"] == "sector-regime-composites"
    gap = {"training": {"current": cell(40.), "no_holding_limit": cell(46.),
                        "no_target_zones": cell(41.), "neither": cell(47.)}}
    decision = decide(gap, spec)
    assert decision["mainly_execution_constraints"] and decision["next_study"] == "versioned-simulation-contract"
    other = {"training": {"current": cell(40.), "no_holding_limit": cell(41.),
                          "no_target_zones": cell(41.), "neither": cell(42.)}}
    assert decide(other, spec)["next_study"] == "close-without-extension"
