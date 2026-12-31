# Frozen latest-year observation

The user asked for a backtest of the latest data after the
[hold-or-switch screen](../results/hold-switch-2026-12-31/README.md).
The earlier [frozen 2026 observation](../results/current-year-observation-2026-12-31/README.md)
stopped at December 29 because Yahoo had not published a finite close.
The [fixed protocol](../configs/experiments/latest_year_observation.json)
replays already fitted development weights, including the closed
hold-or-switch candidate, on completed 2026 sessions through December 30.
It does not fit, select checkpoints, pass a screen or place orders.

## Window

Yahoo history now includes a finite December 30 close for every
evaluation symbol. Completed bars run from January 2, 2024 through
December 30, 2026. Bars before 2026 supply causal warmup only. December 31
is not yet a completed session. The original dataset identity stays
unchanged. Retired 2024+ bars remain closed for selection. The parent
December 29 observation stays frozen.

## Comparison

The frozen seven-feature open-hold ridge, the failed learned-exposure
candidate, the failed SPY-context candidate and the failed hold-or-switch
candidate are replayed against matched holding and always-long under the
open-hold contract. The default 20-session simulator stays frozen.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.latest_year_observation
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.latest_year_observation
```

A 2026 result cannot promote a model or reopen the hold-or-switch
hypothesis. A later screen still needs a new declared hypothesis on the
original 2018–2020 window.
