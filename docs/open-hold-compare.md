# Open-hold supervised and PPO comparison

The [execution-gap replay](../results/execution-gap-2026-12-30/README.md)
found that the 20-session exit accounts for most of the always-long
deficit versus holding. The [fixed protocol](../configs/experiments/open_hold_compare.json)
versions a new simulation contract that keeps the 20-session age scale
and disables the forced exit. The default simulator stays frozen.

## Comparison

Fit an expanding annual seven-feature ridge on the original panel and
train PPO for 49,152 transitions at seed 11. Both arms use the open-hold
contract, matched holding, and the same original 26 symbols. Selected
PPO weights are the checkpoint with the highest 2018–2020 mean net
return. Final weights are the last checkpoint. Reused 2021–2023 results
are exploratory and cannot select checkpoints or pass the screen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.open_hold_compare
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.open_hold_compare --cli-python "$COLAB_CLI_PYTHON"
```

Seed 11 must meet the declared stock, ETF, median-stock and drawdown
gates on 2018–2020 for the supervised control and for PPO selected and
final weights. A failure closes the hypothesis without seeds 23 or 37.

## Interpretation

This is a development screen. Indicators remain features only. A pass
would freeze a candidate for later confirmation. It would not authorize
orders.
