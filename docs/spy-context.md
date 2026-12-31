# SPY-context screen

The [drawdown-exposure screen](../results/drawdown-exposure-2026-12-31/README.md)
cut risk and missed the return gates. The [fixed protocol](../configs/experiments/spy_context.json)
keeps the seven-feature open-hold ridge as the control and adds three
causal SPY context fields. The default simulator stays frozen. PPO stays
closed.

## Comparison

Fit the same expanding annual seven-feature ridge on the original panel.
The candidate adds `market_return_20`, `market_volatility_20` and
`relative_market_return_20`. Both arms use the same sign rule and full
exposure. Reused 2021–2023 results are exploratory and cannot select
checkpoints or pass the screen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.spy_context
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.spy_context --cli-python "$COLAB_CLI_PYTHON"
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.spy_context
```

Fitting requires an owned Colab CPU worker. Seed 11 must meet the declared
stock, ETF, median-stock and drawdown gates on 2018–2020. A failure closes
the hypothesis without seeds 23 or 37. A pass freezes the candidate for
later confirmation. Neither outcome places orders.

Study parameters live in the protocol JSON. Fitted ridge weights and the
evaluation live in the dated results directory.

## Result

[Seed 11 failed](../results/spy-context-2026-12-31/README.md).
The candidate missed the stock and ETF return gates. The hypothesis is
closed without seeds 23 or 37.
