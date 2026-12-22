"""Bounded, historical SPY context. Never an executable daily feed."""

from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path

from rl_stocks.core.contracts import canonical, digest, utcnow
from rl_stocks.core.files import write_once

START = date(2016, 1, 1)
END = date(2020, 12, 3)  # Exclusive, aligned with the original purged training end.
SOURCE = dict(provider="alpaca", feed="sip", symbol="SPY", adjustment="split",
              timeframe="5Min", start=str(START), end_exclusive=str(END),
              timestamp="bar_start_utc", publication_lag_minutes=15, executable=False)


def acquire(root, *, client=None):
    """Cache verified month chunks, including extended hours for source auditing."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    from rl_stocks.data.providers.alpaca.credentials import credentials
    from rl_stocks.data.providers.alpaca.transport import BoundedSession

    root = Path(root) / digest(SOURCE)
    owned = client is None
    try:
        chunks = []
        begin = START
        while begin < END:
            end = min((begin + timedelta(days=32)).replace(day=1), END)
            key = root / (str(begin) + ".json")
            if not key.exists():
                if client is None:
                    client = StockHistoricalDataClient(*credentials())
                    client._session.close()
                    client._session = BoundedSession()
                    client._retry = 2
                    client._retry_wait = 1
                response = client.get_stock_bars(StockBarsRequest(
                    symbol_or_symbols="SPY", timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                    start=datetime.combine(begin, datetime.min.time(), UTC),
                    end=datetime.combine(end, datetime.min.time(), UTC) - timedelta(seconds=1),
                    feed=DataFeed.SIP, adjustment=Adjustment.SPLIT))
                bars = response.model_dump(mode="json")["data"]["SPY"]
                chunk = dict(start=str(begin), end_exclusive=str(end), source=SOURCE,
                             retrieved_time=utcnow(), bars=bars)
                validate_chunk(chunk, begin, end)
                write_once(root / "chunks" / (digest(chunk) + ".json"), canonical(chunk))
                write_once(key, canonical({"sha256": digest(chunk)}))
            identity = json.loads(key.read_text())["sha256"]
            if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
                raise ValueError("invalid SPY chunk identity")
            chunk = json.loads((root / "chunks" / (identity + ".json")).read_text())
            if digest(chunk) != identity:
                raise ValueError("cached SPY chunk checksum mismatch")
            validate_chunk(chunk, begin, end)
            chunks.append(chunk)
            begin = end
        return chunks
    finally:
        if owned and client is not None:
            client._session.close()


def validate_chunk(chunk, begin, end):
    if (chunk["source"] != SOURCE or chunk["start"] != str(begin)
            or chunk["end_exclusive"] != str(end) or not chunk["bars"]):
        raise ValueError("fixed nonempty SPY source required")
    previous = None
    for row in chunk["bars"]:
        stamp = datetime.fromisoformat(row["timestamp"])
        if (row["symbol"] != "SPY" or stamp.utcoffset() != timedelta(0)
                or not begin <= stamp.date() < end or (previous and previous >= stamp)):
            raise ValueError("expected ordered UTC SPY bars within requested month")
        previous = stamp
