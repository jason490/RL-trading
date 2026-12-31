# Drawdown-exposure screen

The [open-hold comparison](../results/open-hold-compare-2026-12-30/README.md)
found that the seven-feature ridge beat holding on 2018–2020 net return and
missed the ETF drawdown gate. The [fixed protocol](../configs/experiments/drawdown_exposure.json)
keeps that ridge as the direction control and tests one learned exposure
change. The default simulator stays frozen. PPO stays closed.

## Comparison

Fit the same expanding annual seven-feature ridge on the original panel.
The control requests full long or short exposure from the forecast sign.
The candidate keeps that direction and fits a second ridge on
`volatility_20`, `atr_14_ratio` and causal `price_drawdown_252` to predict
the next-session absolute return. Exposure magnitude is the train-only
median absolute return divided by that forecast, capped at 1. A fixed
half-exposure overlay is reported only as a diagnostic. Reused 2021–2023
results are exploratory and cannot select checkpoints or pass the screen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.drawdown_exposure
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.drawdown_exposure --cli-python "$COLAB_CLI_PYTHON"
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.drawdown_exposure
```

Fitting requires an owned Colab CPU worker. Seed 11 must meet the declared
stock, ETF, median-stock and drawdown gates on 2018–2020. A failure closes
the hypothesis without seeds 23 or 37. A pass freezes the candidate for
later confirmation. Neither outcome places orders.

Study parameters live in the protocol JSON. Fitted ridge weights, risk
scales and the evaluation live in the dated results directory.

## Result

[Seed 11 failed](../results/drawdown-exposure-2026-12-31/README.md).
The candidate cut ETF drawdown and missed the return gates. The
hypothesis is closed without seeds 23 or 37.
