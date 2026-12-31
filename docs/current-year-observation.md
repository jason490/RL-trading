# Frozen 2026 observation

The user asked for a current-year backtest after the
[drawdown-exposure](../results/drawdown-exposure-2026-12-31/README.md) and
[SPY-context](../results/spy-context-2026-12-31/README.md) screens. The
[fixed protocol](../configs/experiments/current_year_observation.json)
replays already fitted development weights on completed 2026 sessions.
It does not fit, select checkpoints, pass a screen or place orders.

## Window

Yahoo history through December 30, 2026 included an incomplete last bar
with a nonfinite close. That session is excluded. Completed bars run from
January 2, 2024 through December 29, 2026. Bars before 2026 supply causal
warmup only. The original dataset identity stays unchanged. Retired 2024+
bars remain closed for selection.

## Comparison

The frozen seven-feature open-hold ridge, the failed learned-exposure
candidate and the failed SPY-context candidate are replayed against
matched holding and always-long under the open-hold contract. The default
20-session simulator stays frozen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.current_year_observation
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.current_year_observation
```

A 2026 result cannot promote a model. A later screen still needs a new
declared hypothesis on the original 2018–2020 window.

The later [latest-year observation](latest-year-observation.md) includes
the completed December 30 session and the closed hold-or-switch
candidate. This December 29 record stays frozen.
