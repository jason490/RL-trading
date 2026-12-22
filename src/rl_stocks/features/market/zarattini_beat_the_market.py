"""Zarattini noise breakouts on completed five-minute regular-session bars."""

from dataclasses import dataclass
from datetime import timedelta
import math
from statistics import mean, stdev

from rl_stocks.data.validation.bars import timestamp

STEP = timedelta(minutes=5)
NAMES = ("spy_zarattini_ready", "spy_zarattini_signal", "spy_zarattini_sigma",
         "spy_zarattini_vwap_distance", "spy_zarattini_realized_vol")


@dataclass(frozen=True)
class Checkpoint:
    session: str
    event_time: str
    available_time: str
    close: float
    noise_sigma: float
    noise_upper: float
    noise_lower: float
    vwap: float
    realized_vol: float

    @property
    def signal(self):
        if self.realized_vol == 0:
            return 0
        return int(self.close > self.noise_upper) - int(self.close < self.noise_lower)

    @property
    def exit_long(self):
        return self.close < max(self.noise_upper, self.vwap)

    @property
    def exit_short(self):
        return self.close > min(self.noise_lower, self.vwap)


def zarattini_beat_the_market(sessions, bars):
    """Yield half-hour checkpoints using a complete XNYS schedule and SPY SIP bars.

    Sessions are pairs of UTC open/close datetimes. A missing bar invalidates
    the current VWAP prefix. An unavailable historical slot never borrows from
    an older date. Prior daily closes use only the scheduled final bar.
    """
    indexed = {}
    previous = None
    for bar in bars:
        stamp = timestamp(bar["timestamp"])
        if (bar["symbol"] != "SPY" or (previous is not None and stamp <= previous)
                or stamp.minute % 5 or stamp.second or stamp.microsecond):
            raise ValueError("ordered unique five-minute SPY timestamps required")
        previous = stamp
        indexed[stamp] = bar
    history, closes = [], []
    last_end = None
    for start, end in sessions:
        if (start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0)
                or (last_end and start <= last_end) or end <= start or (end - start) % STEP):
            raise ValueError("ordered UTC exchange sessions required")
        last_end = end
        opening = indexed.get(start)
        moves = {}
        volume = weighted = 0.
        complete = True
        vol = None
        if len(closes) == 15 and None not in closes:
            vol = stdev(b / a - 1 for a, b in zip(closes, closes[1:]))
        for slot in range(1, (end - start) // STEP + 1):
            close_time = start + slot * STEP
            bar = indexed.get(close_time - STEP)
            if bar is None:
                complete = False
                continue
            o, h, low, c, v = (bar[k] for k in ("open", "high", "low", "close", "volume"))
            if (not all(type(x) in (int, float) and math.isfinite(x) for x in (o, h, low, c, v))
                    or not 0 < low <= min(o, c) <= max(o, c) <= h or v < 0):
                raise ValueError("invalid regular-session OHLCV")
            if opening is None:
                continue
            price = opening["open"]
            moves[slot] = abs(c / price - 1)
            volume += v
            weighted += (h + low + c) / 3 * v
            if (slot % 6 or close_time >= end or not complete or not volume or vol is None
                    or len(history) != 14 or any(slot not in day for day in history)):
                continue
            sigma = mean(day[slot] for day in history)
            yield Checkpoint(str(start.date()), close_time.isoformat(),
                             (close_time + timedelta(minutes=15)).isoformat(), c, sigma,
                             max(price, closes[-1]) * (1 + sigma),
                             min(price, closes[-1]) * (1 - sigma), weighted / volume, vol)
        closes = (closes + [indexed.get(end - STEP, {}).get("close")])[-15:]
        history = (history + [moves])[-14:]


def daily_inputs(checkpoints, session, decision_time, *, masked=False):
    """Only the scheduled 15:30 New York reading may inform the next open."""
    from zoneinfo import ZoneInfo

    point = checkpoints.get(session)
    if (masked or point is None or timestamp(point.available_time) > timestamp(decision_time)):
        return [0.] * len(NAMES)
    event = timestamp(point.event_time).astimezone(ZoneInfo("America/New_York"))
    if (point.session != session or str(event.date()) != session
            or (event.hour, event.minute) != (15, 30)
            or timestamp(point.available_time) < timestamp(point.event_time)):
        raise ValueError("same-session published 15:30 checkpoint required")
    return [1., float(point.signal), point.noise_sigma, point.close / point.vwap - 1,
            point.realized_vol]
