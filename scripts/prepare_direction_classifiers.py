"""Build the exact pre-2021 classification payload from local research sources."""

from rl_stocks.core.contracts import canonical, digest
from rl_stocks.core.files import write_once
from rl_stocks.data.generation.datasets import read_dataset
from rl_stocks.data.generation.zarattini import context
from rl_stocks.data.providers.alpaca.intraday import acquire
from rl_stocks.training.supervised.direction_data import ROOT, PAYLOAD, build, protocol


def main():
    base = ROOT / "data/datasets"
    spec = protocol()
    daily, _ = context(acquire(ROOT / "data/raw/zarattini"), spec["source_context"])
    payload = build(read_dataset(base / spec["dataset"]), daily)
    if digest(payload) != PAYLOAD:
        raise ValueError("training inputs or labels differ from approved payload")
    write_once(base / PAYLOAD / "dataset.json", canonical(payload))
    print(base / PAYLOAD / "dataset.json")


if __name__ == "__main__":
    main()
