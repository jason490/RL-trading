# Hold-or-switch screen

The [frozen 2026 observation](../results/current-year-observation-2026-12-31/README.md)
found that the saved seven-feature ridge trailed holding after the weights
were frozen. Year slices of the earlier open-hold path also show that the
same sign rule already trailed holding in 2019. The
[fixed protocol](../configs/experiments/hold_switch.json) keeps that ridge
as the forecast control and tests one cost-aware hold-or-switch action.
The default simulator stays frozen. PPO stays closed. No new feature
family is added.

## Comparison

Fit the same expanding annual seven-feature ridge on the original panel.
The control requests full long or short exposure from the forecast sign.
The candidate starts long. It repeats the current side unless the absolute
forecast exceeds the modeled round-trip cost of 6 basis points. A larger
forecast requests the forecast sign at full exposure. Reused 2021–2023
results are exploratory and cannot select checkpoints or pass the screen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.hold_switch
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.hold_switch --cli-python "$COLAB_CLI_PYTHON"
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.hold_switch
```

Fitting requires an owned Colab CPU worker. Seed 11 must meet the declared
stock, ETF, median-stock and drawdown gates on 2018–2020, and must keep
mean excess of at least −2 points in every rising training year. A failure
closes the hypothesis without seeds 23 or 37. A pass freezes the candidate
for later confirmation. Neither outcome places orders.

Study parameters live in the protocol JSON. Fitted ridge weights and the
evaluation live in the dated results directory.

## Result

[Seed 11 failed](../results/hold-switch-2026-12-31/README.md).
The candidate beat holding on the 2018–2020 mean and missed the stock
drawdown gate and the 2019 rising-year gate. The hypothesis is closed
without seeds 23 or 37.

The later [latest-year observation](../results/latest-year-observation-2026-12-31/README.md)
replays the frozen development weights on completed 2026 sessions
through December 30. That diagnostic cannot reopen the hypothesis.
