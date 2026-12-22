"""Build the historical SPY context table for optional supervised inputs."""

from dataclasses import asdict
from zoneinfo import ZoneInfo

from rl_stocks.core.contracts import digest
from rl_stocks.data.providers.alpaca.intraday import START, END
from rl_stocks.data.validation.bars import timestamp
from rl_stocks.features.market.zarattini_beat_the_market import STEP, zarattini_beat_the_market


def context(chunks, expected_sha256):
    import exchange_calendars as xc
    if digest([digest(c["bars"]) for c in chunks]) != expected_sha256:
        raise ValueError("SPY source revision changed")
    calendar = xc.get_calendar("XNYS", start=str(START), end=str(END))
    sessions = [(calendar.session_open(day).to_pydatetime(),
                 calendar.session_close(day).to_pydatetime())
                for day in calendar.sessions if START <= day.date() < END]
    bars = [b for chunk in chunks for b in chunk["bars"]]
    stamps = {timestamp(b["timestamp"]) for b in bars}
    expected = {start + i * STEP for start, end in sessions for i in range((end - start) // STEP)}
    points = list(zarattini_beat_the_market(sessions, bars))
    ny = ZoneInfo("America/New_York")
    daily = {p.session: p for p in points
             if timestamp(p.event_time).astimezone(ny).strftime("%H:%M") == "15:30"}
    return daily, dict(sessions=len(sessions), total_bars=len(bars),
                       regular_bars=len(expected & stamps), checkpoints=len(points),
                       missing_regular_bars=sorted(d.isoformat() for d in expected - stamps),
                       daily_points=len(daily), chunks_sha256=digest([digest(c) for c in chunks]),
                       checkpoints_sha256=digest([asdict(p) for p in points]))
