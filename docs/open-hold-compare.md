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
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.open_hold_compare
```

Seed 11 must meet the declared stock, ETF, median-stock and drawdown
gates on 2018–2020 for the supervised control and for PPO selected and
final weights. A failure closes the hypothesis without seeds 23 or 37.

## Result

The [December 30 comparison](../results/open-hold-compare-2026-12-30/README.md)
failed the seed-11 screen. Holding returned 56.45% on 2018–2020.
The supervised ridge returned 66.39% and beat holding on stocks and
ETFs, with median stock excess +10.26 points. ETF mean drawdown was
−36.83% versus −34.07% for holding, a 2.75-point gap beyond the
declared 2-point limit. PPO selected the 49,152-step checkpoint and
returned 37.14%, trailing holding on stocks and ETFs. Always-long
returned 54.16%, matching the earlier no-holding-limit diagnostic.
Reused 2021–2023 holding was 30.60%; supervised 5.06%; PPO 8.74%.
Those later dates stay exploratory. The hypothesis is closed without
seeds 23 or 37. Colab CPU session `rl-stocks-cpu-a351f82bbfe0` completed
in Python 3.13.18. Three earlier owned sessions stopped after
engineering failures. All four owned sessions stopped.

## Interpretation

This is a development screen. Indicators remain features only. A pass
would freeze a candidate for later confirmation. It would not authorize
orders.
