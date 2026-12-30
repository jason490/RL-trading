"""Align confirmed SwingTrend observations to the original daily panel."""

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.features.market_structure.swing import NAMES, measurements
from rl_stocks.training.supervised import momentum_data, swing_spec


def checked_series(bars):
    values = measurements(bars)
    for end in (201, len(bars)//2, len(bars)-1):
        if measurements(bars[:end]) != values[:end]:
            raise ValueError("earlier swing state changed")
    return values


def preflight():
    from importlib.metadata import distribution
    from rl_stocks.inference.bundle import checksum

    file = distribution("swingtrend").locate_file("swingtrend/Swing.py")
    if checksum(file) != swing_spec.protocol()["swingtrend"]["source_sha256"]:
        raise ValueError("unverified SwingTrend code")
    return momentum_data.preflight(fields=NAMES, compute=checked_series, ready_index=NAMES.index("swing_stable"))


def validate(data):
    if digest(data) != swing_spec.PAYLOAD or data["parent"] != swing_spec.protocol()["input"]:
        raise ValueError("locked SwingTrend payload required")
    return data


def folds(data):
    yield from momentum_data.paired_folds(validate(data), swing_spec.protocol())


if __name__ == "__main__":
    data = validate(preflight())
    write_once(swing_spec.ROOT / "data/datasets" / swing_spec.PAYLOAD / "dataset.json", canonical(data))
    print(digest(data), len(data["rows"]), data["minimum_prior_bars"])
