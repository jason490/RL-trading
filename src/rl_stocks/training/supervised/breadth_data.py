"""Preserve every risk fold and bootstrap while changing only price features."""

from rl_stocks.features.market.breadth import NAMES, breadth
from rl_stocks.training.supervised.breadth_spec import protocol
from rl_stocks.training.supervised.peer import groups
from rl_stocks.training.supervised.session_risk_data import paired_folds, validate


def transform(rows):
    funds = groups(rows)
    output = []
    for start in range(0, len(rows), 26):
        batch = rows[start:start+26]
        stocks = [(row[1], *row[4][:2]) for row, etf in zip(batch, funds, strict=True) if not etf]
        values = breadth(stocks, batch[0][1])
        output.extend(r[:4]+[[r[4][1], *values], r[5]] for r in batch)
    return output


def folds(data):
    spec = protocol()
    if list(NAMES) != spec["features"]:
        raise ValueError("breadth schema changed")
    yield from paired_folds(transform(validate(data)["rows"]), spec, NAMES)
