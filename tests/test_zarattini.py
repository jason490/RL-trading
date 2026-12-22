from dataclasses import replace
from datetime import datetime, UTC, timedelta

import pytest

from rl_stocks.evaluation.zarattini import annual_returns, protocol, replay
from rl_stocks.features.market.zarattini_beat_the_market import (
    STEP, daily_inputs, zarattini_beat_the_market,
)
from rl_stocks.models.momentum import TimeSeriesMomentum
from rl_stocks.models.regime.gaussian import GaussianRegime


def sample():
    sessions, bars = [], []
    for day in range(16):
        start = datetime(2019, 1, 2, 14, 30, tzinfo=UTC) + timedelta(days=day)
        sessions.append((start, start + 78 * STEP))
        for n in range(78):
            c = 101 if n % 2 else 99
            if n == 77:
                c = 100 + day % 3
            if day == 15:
                c = 105 if n < 6 else 98
            bars.append(dict(timestamp=(start + n * STEP).isoformat(), symbol="SPY",
                             open=100, high=max(c, 100), low=min(c, 100), close=c, volume=10))
    return sessions, bars


def test_same_slot_gap_anchor_vwap_and_published_daily_features():
    sessions, bars = sample()
    points = list(zarattini_beat_the_market(sessions, bars))
    first, last = points[0], points[-1]
    assert len(points) == 12 and first.event_time[11:16] == "15:00"
    assert first.noise_sigma == pytest.approx(.01)
    assert first.noise_upper == pytest.approx(102 * 1.01)
    assert first.noise_lower == pytest.approx(99)
    assert first.vwap == pytest.approx(310 / 3)
    assert first.signal == 1 and last.signal == -1
    assert first.exit_short and not first.exit_long and last.exit_long and not last.exit_short
    daily = {last.session: last}
    assert daily_inputs(daily, last.session, last.event_time) == [0.] * 5
    assert daily_inputs(daily, last.session, last.available_time)[:2] == [1., -1.]
    assert daily_inputs(daily, last.session, last.available_time, masked=True) == [0.] * 5
    with pytest.raises(ValueError):
        daily_inputs({last.session: first}, last.session, last.available_time)
    with pytest.raises(ValueError):
        daily_inputs({last.session: replace(last, session="2000-01-01")}, last.session,
                     last.available_time)


def test_future_mutation_missing_prefix_short_sessions_and_no_history_substitution():
    sessions, bars = sample()
    expected = list(zarattini_beat_the_market(sessions, bars))
    bars[-1].update(high=400, close=400)
    assert list(zarattini_beat_the_market(sessions, bars)) == expected
    # 09:55 in yesterday's data is absent. No borrowing day zero's reading.
    missing = bars.copy()
    del missing[-156 + 5]
    assert list(zarattini_beat_the_market(sessions, missing)) == expected[1:]
    del bars[-78 + 7]
    assert list(zarattini_beat_the_market(sessions, bars)) == expected[:1]
    start, _ = sessions[-1]
    sessions[-1] = (start, start + 42 * STEP)
    assert len(list(zarattini_beat_the_market(sessions, sample()[1]))) == 6


def test_invalid_data_and_wrong_split_rejected():
    sessions, bars = sample()
    with pytest.raises(ValueError):
        list(zarattini_beat_the_market(sessions, bars + bars[-1:]))
    bars[-1]["volume"] = float("nan")
    with pytest.raises(ValueError):
        list(zarattini_beat_the_market(sessions, bars))
    with pytest.raises(ValueError, match="training-only"):
        replay("gaussian", {"split": "validation"}, {"split": "train"}, {})


def test_forward_filter_symmetry_neutral_and_one_year_window():
    assert GaussianRegime().update(0, 0) == .5
    a, b = GaussianRegime(), GaussianRegime()
    for value in [.01, -.02, .03]:
        assert a.update(value, .02, 1) + b.update(-value, .02, -1) == pytest.approx(1)
    assert a.action()[0] == 1 and b.action()[0] == -1
    m = TimeSeriesMomentum()
    m.update(1.)
    with pytest.raises(ValueError):
        m.action()
    for _ in range(251):
        m.update(3.)
    m.update(2.)
    assert m.action()[0] == 1
    m.update(1.)
    assert m.action()[0] == -1
    m.update(3.)
    assert m.action()[0] == 0.
    assert protocol()["training_performed"] is False


def test_annual_slices_carry_previous_year_equity():
    rows = [dict(session="2018-12-31", equity=125000), dict(session="2019-01-02", equity=100000)]
    assert annual_returns(rows) == pytest.approx({"2018": .25, "2019": -.2})
