"""Optional daily EMA and stochastic momentum measurements for learned models."""

import numpy as np
import pandas as pd

from rl_stocks.data.validation.bars import timestamp, validate
from rl_stocks.features.registry.assemble import assemble

NAMES = ("ohlc4_ema7_gap", "ohlc4_ema13_gap", "ema7_13_cross", "smi_35_30", "smi_signal_9", "smi_ready")


def measurements(bars):
    """One row per completed bar of a single instrument, in availability order."""
    validate(bars)
    times = [timestamp(b.available_time) for b in bars]
    if len({b.symbol for b in bars}) != 1 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("one symbol with increasing availability required")
    # Only incorporate splits that have already taken effect.
    factor = np.cumprod([b.split for b in bars])
    prices = pd.DataFrame([(b.open, b.high, b.low, b.close) for b in bars],
                          columns=["open", "high", "low", "close"]).mul(factor, axis=0)
    average = prices.mean(axis=1)
    close = prices.close
    fast = close.ewm(span=7, adjust=False).mean()
    slow = close.ewm(span=13, adjust=False).mean()
    spread = fast - slow
    up = (spread > 0) & (spread.shift() <= 0)
    down = (spread < 0) & (spread.shift() >= 0)

    def smooth(values):
        first = values.ewm(span=30, adjust=False).mean()
        return first.ewm(span=30, adjust=False).mean()

    high = prices.high.rolling(35).max()
    low = prices.low.rolling(35).min()
    width = smooth(high - low)
    # Store the oscillator as a fraction of 100. Undefined values carry a mask.
    smi = 2 * smooth(close - (high + low) / 2) / width.where(width > 1e-12)
    signal = smi.ewm(span=9, adjust=False).mean().where(smi.notna())
    values = np.column_stack((average / fast - 1, average / slow - 1, up.astype(int) - down.astype(int),
                              smi.fillna(0), signal.fillna(0), smi.notna().astype(int)))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite daily momentum")
    return values.tolist()


def augmented_daily(bars):
    """Return a separate research input schema without altering frozen daily features."""
    extra = measurements(bars)
    rows, names = assemble(bars)
    for row in rows:
        row["values"].extend(extra[row["bar"]])
    return rows, names + list(NAMES)
