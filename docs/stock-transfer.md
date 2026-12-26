# Transfer to different stocks

The [fixed protocol](../configs/experiments/stock_transfer.json) asks whether the
one-session and separated ridge ensembles carry over to other symbols in the
same years. The former had the most stock wins and the latter the highest
mean return among three-seed arms in the eight recent supervised comparisons.
This retrospective choice rules out treating the result as independent proof.

## Replay

Run `python -m rl_stocks.evaluation.stock_transfer` in the project environment
with the original immutable daily dataset, the [horizon](holding-horizon.md)
and [carry](eligible-carry.md) payloads, and both Colab exports retained locally.
The command checks file hashes, annual training metadata, preprocessing and
forecasts, then reproduces the six original account path hashes. It uses all
85 other stocks in the train split. Each must have the same execution calendar
and availability times as the original panel. Only completed bars and the
original market averages can contribute to the prediction. Each annual model
uses its own saved scaling. Requests and balances carry across years.

## Interpretation

The two cohorts share dates and market shocks. These additional stocks were
absent from the two predictors' fits but may have appeared in other research.
The available universe is subject to survivorship bias. There are no new
ETFs. Compare each cohort against its own holding returns. Three seeds on
the same stocks do not provide three independent market histories.

Count profitable accounts separately from accounts ahead of holding. Partial
exits count separately in exit-fill diagnostics, which omit entry fees.
Equity returns include all simulated expenses. Negative holding outcomes
define a reporting cohort only. No checkpoint selection, promotion or
inference about current news or future performance follows from this audit.
