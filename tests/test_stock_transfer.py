from dataclasses import asdict

import pytest
from test_core import bar

from rl_stocks.evaluation.stock_transfer import context, protocol, transfer_rows


def test_locked_transfer_market_excludes_extra_symbols():
    assert protocol()["arms"] == ["one", "separated"]
    rows = [[k, "t", "next", None, list(range(19)), None] for k in ("A", "B")]
    assert context(rows, {"A", "B"}) == {"t": list(range(13, 19))}
    with pytest.raises(ValueError, match="panel"):
        context(rows, {"A"})
    rows[1][4][-1] += 1
    with pytest.raises(ValueError, match="market"):
        context(rows, {"A", "B"})


def test_extra_stock_inputs_use_only_completed_bars_and_original_market():
    bars = [asdict(bar(f"2020-01-{i:02}")) for i in range(1, 24)]
    episode = dict(split="train", bars=bars, atr=[1.]*23, features=[[1.]*7 for _ in bars])
    market = {b["available_time"]: [2.]*6 for b in bars[-3:-1]}
    calendar = [b.copy() for b in bars[-3:]]
    windows, years = transfer_rows({"X": episode}, calendar, market)
    assert windows["X"]["bars"] == calendar
    assert years["2020"][0][1] == [1.]*7+[0.]*6+[2.]*6
    bars[-2]["close"] += .5
    episode["features"][-2][0] += 1
    updated = transfer_rows({"X": episode}, calendar, market)[1]["2020"]
    assert updated[0] == years["2020"][0]
    assert updated[1] != years["2020"][1]
    with pytest.raises(ValueError, match="calendar"):
        transfer_rows({"X": dict(episode, split="validation")}, calendar, market)
    bars[-1]["available_time"] = bars[-2]["available_time"]
    with pytest.raises(ValueError, match="calendar"):
        transfer_rows({"X": episode}, calendar, market)
