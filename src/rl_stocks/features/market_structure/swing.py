"""Confirmation-time SwingTrend state for a single daily price series."""

from importlib.metadata import version
import math

from rl_stocks.data.validation.bars import timestamp, validate

NAMES = ("swing_trend", "swing_stable", "swing_sideways", "swing_bars_since",
         "swing_leg_count", "swing_breakout", "swing_reversal",
         "coc_distance", "coc_present", "sph_distance", "sph_present",
         "spl_distance", "spl_present")
DIRECTION = {None: 0, "UP": 1, "DOWN": -1}


def measurements(bars):
    """Snapshot state immediately after each completed bar, never at a past pivot."""
    from swingtrend import Swing

    if version("swingtrend") != "2.0.4":
        raise ValueError("locked SwingTrend version required")
    validate(bars)
    if len({b.symbol for b in bars}) != 1:
        raise ValueError("one instrument required")

    def breakout(state, date, close, breakout_level):
        events[0] = DIRECTION[state.trend]

    def reversal(state, date, close, reversal_level):
        events[1] = DIRECTION[state.trend]

    state = Swing(retrace_threshold_pct=5., sideways_threshold=20, minimum_bar_count=40,
                  on_breakout=breakout, on_reversal=reversal, debug=False)
    rows = []
    previous = None
    factor = 1.
    for bar in bars:
        decision = timestamp(bar.available_time)
        if previous is not None and decision <= previous:
            raise ValueError("strictly increasing availability required")
        previous = decision
        events = [0, 0]
        factor *= bar.split
        close = bar.close * factor
        state.identify(decision, bar.high * factor, bar.low * factor, close)
        values = [DIRECTION[state.trend], int(state.is_trend_stable), int(state.is_sideways),
                  int(state.bars_since), int(state.leg_count), *events]
        for level in (state.coc, state.sph, state.spl):
            values.extend([0., 0] if level is None else [close / level - 1., 1])
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite swing state")
        rows.append(values)
    return rows
