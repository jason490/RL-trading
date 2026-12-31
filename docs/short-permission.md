# Short-permission screen

The [hold-or-switch screen](../results/hold-switch-2026-12-31/README.md)
kept the seven-feature ridge and changed only the action. Seed 11 beat
holding on the 2018–2020 mean and missed the stock drawdown and 2019
rising-year gates. A saved-path diagnosis of that same 2018–2020 window
found that 2019 short forecasts had a hit rate below one half and a
positive mean next-session return. The
[fixed protocol](../configs/experiments/short_permission.json) keeps the
sign-rule control and tests one causal short-permission rule. The default
simulator stays frozen. PPO stays closed. Hold-or-switch stays closed.
No new feature family is added. Frozen 2026 observations cannot choose
this hypothesis or its threshold.

## Comparison

Fit the same expanding annual seven-feature ridge on the original panel.
The control requests full long or short exposure from the forecast sign.
The candidate requests long on a positive forecast and cash on a zero
forecast. A negative forecast requests short only after that symbol has
at least 20 completed short-forecast labels under the active model and
those labels have a negative mean realized return. Otherwise the
negative forecast requests long. Reused 2021–2023 results are
exploratory and cannot select checkpoints or pass the screen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.short_permission
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.short_permission --cli-python "$COLAB_CLI_PYTHON"
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.short_permission
```

Fitting requires an owned Colab CPU worker. Seed 11 must meet the declared
stock, ETF, median-stock and drawdown gates on 2018–2020, and must keep
mean excess of at least −2 points in every rising training year. A failure
closes the hypothesis without seeds 23 or 37. A pass freezes the candidate
for later confirmation. Neither outcome places orders.

Study parameters live in the protocol JSON. Fitted ridge weights and the
evaluation live in the dated results directory.

## Result

[Seed 11 failed](../results/short-permission-2026-12-31/README.md).
The candidate returned 52.82% versus holding 56.45% on 2018–2020 and
missed the stock, ETF, median-stock, drawdown and 2019 rising-year
gates. The hypothesis is closed without seeds 23 or 37.
