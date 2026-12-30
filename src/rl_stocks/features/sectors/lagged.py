"""Synchronized market and relative sector returns at a completed close."""

from rl_stocks.data.validation.bars import timestamp

WINDOWS = (1, 5, 20)
WIDTH = 2*len(WINDOWS)


def fields(names):
    return tuple(f"{symbol}_{part}_{window}" for symbol in names
                 for window in WINDOWS for part in ("overnight", "intraday"))


def parts(bars, i):
    if not max(WINDOWS) <= i < len(bars):
        raise ValueError("20 completed returns required")
    gaps, intraday = [], []
    for j in range(i-max(WINDOWS)+1, i+1):
        prev, cur = bars[j-1], bars[j]
        if (prev.symbol != cur.symbol or not prev.session < cur.session
                or timestamp(prev.available_time) >= timestamp(cur.open_time)
                or timestamp(cur.available_time) > timestamp(bars[i].available_time)):
            raise ValueError("chronological and available bars required")
        gaps.append((cur.open+cur.dividend)*cur.split/prev.close - 1.)
        intraday.append(cur.close/cur.open - 1.)
    return [sum(v[-w:])/w for w in WINDOWS for v in (gaps, intraday)]


def relative(panel, names, i):
    """First block is the benchmark. Each remaining block is relative to it."""
    market = panel[names[0]]
    stamps = [(b.session, b.available_time) for b in market[i-20:i+1]]
    baseline = parts(market, i)
    result = baseline.copy()
    for key in names[1:]:
        series = panel[key]
        if [(b.session, b.available_time) for b in series[i-20:i+1]] != stamps:
            raise ValueError("sector and market observations must be synchronous")
        result.extend(v-m for v, m in zip(parts(series, i), baseline, strict=True))
    return result
