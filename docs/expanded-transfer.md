# Frozen replay on the 22 November stocks

The [fixed protocol](../configs/experiments/expanded_transfer.json) asks whether
the six frozen models keep their ranking on every additional November stock.
The earlier [85-stock replay](stock-transfer.md) used names already present in
the original daily dataset. These 22 histories were acquired later. Twenty
have complete 2018–2020 coverage. DOW and FOX list in 2019 and are scored
from the August 6, 2019 policy anchor only.

## Replay

Use the original immutable daily dataset, the carry, horizon and policy-tree
payloads, the three frozen Colab model exports, and the saved November
snapshots. The command checks source OHLCV, corporate actions, timestamps,
XNYS sessions, model hashes and original predictions, then replays each
model in separate $100,000 accounts against matched holding.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.expanded_transfer
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.expanded_transfer
```

The Colab CPU job uses the same audit after a clean committed source tree:

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.expanded_transfer --cli-python "$COLAB_CLI_PYTHON"
```

No fitting, threshold change or model reselection is allowed. Full-history
and shorter panels stay separate. Later splits remain closed.

## Result

The [December 30 replay](../results/expanded-transfer-2026-12-30/README.md)
found that all six frozen models trailed holding on the 20 full-history
names. Policy trees were closest and had a smaller mean drawdown. The
shorter DOW and FOX window is a separate two-stock diagnostic. No model
advanced.

## Interpretation

The 22 names share dates and market shocks with earlier panels. They were
absent from the six models' fits but may have appeared in other research.
The available universe is subject to survivorship bias. Three seeds on the
same stocks are not three independent market histories. Rankings are
descriptive. A result here cannot promote a model or authorize orders.
