# Can another sector improve a forecast?

[The completed comparison](../results/sector-leads-2026-12-30/README.md)
failed on all three seeds. To regenerate the public chart and source
table use `PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.sector_leads`.

The [sector comparison](../results/policy-trees-2026-12-30/README.md)
groups existing account returns by sector. It found the same winning model
on both sets of stocks in four of 11 cases. That is a different question
from whether returns in one sector help predict another.

The [registered forecast study](../configs/experiments/sector_leads.json)
uses sector ETF prices directly. Its motivation is the question of delayed
information in [Hong, Torous and Valkanov](https://www.sciencedirect.com/science/article/pii/S0304405X06001383).
Their work concerns industry portfolios and the broad market. This experiment
checks a shorter horizon, after the next executable open, using ETF returns
relative to SPY. It does not attempt to reproduce the paper.

## Source and time boundaries

Use the [immutable Yahoo snapshot](../results/stock-pull-2026-10-19/manifest.json)
and verify prices, adjustments, availability and all expected XNYS sessions.
The matching SPY episode must have a verified training calendar ending
December 2, 2020. Its last close supplies the conservative release time for
the last outcome. No subsequent training, validation or retired-test outcome
enters a fold. The retrospective snapshot may include later vendor corrections.

- The main panel uses SPY, XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV and XLY
  from January 2010 onward. There are 2,727 complete decision and label pairs.
- XLRE begins in October 2015 and XLC in June 2018. The separate extended panel
  adds both, with 598 observations after warmup. Only 2020 is scored, and
  this check cannot overturn a failed main study. There is no backfilling.
- The model receives ETF returns, with no stock membership, issuer sector,
  future classifications or future price adjustments as input fields.

## Targets and controls

At close t, calculate mean close-to-open and open-to-close returns across
one, five and twenty completed sessions. Include cash dividends going ex
at the open in the overnight component. Keep the six SPY fields. Subtract
each of these from its matching sector field before training.

Forecast each sector's total open-to-open return from t+1 to t+2 minus
SPY's return over the same interval. Apply dividends going ex at the
second open. Use only outcomes available strictly before the first
forecast of the year. A forecast of a relative gain can accompany an
absolute loss. No trading costs, actions, sizing or profit claims are
attached to this forecast diagnostic.

| Execution year | Eligible dates | Forecast dates | Targets |
| --- | ---: | ---: | ---: |
| 2018 | 1,990 | 251 | 9 |
| 2019 | 2,241 | 252 | 9 |
| 2020 | 2,493 | 232 | 9 |
| 2020 extended | 364 | 232 | 11 |

Train a ridge model per target with its own sector plus SPY and a second
model with all sectors plus SPY. Give both the same training dates,
standardization, ridge penalty and 16 circular block resamples per seed.
Use 20-session blocks and seeds 11, 23 and 37. Verify that the own-sector
model has zero slopes on all other sector inputs. Save the fitted intercept,
slopes, normalizer, sample and date hashes, and native predictions. Only
the final ensemble is scored.

## Interpreting results

The main comparison has 735 forecast dates and 6,615 sector outcomes
per seed. These outcomes are dependent. Score squared errors against
the own-sector control, eligible historical mean and zero excess. Report
error in basis points and average daily sector rank correlation, omitting
dates with constant ranks. Calculate relative error reduction as one minus
the ratio of total squared errors. Average paired seed losses before the
aggregate calculation.

Require at least 1% error reduction against every control, improvements in
two years and at least five sectors, and positive improvement after removing
any single date or calendar month touching either open. Also require a
positive fifth percentile among 2,000 paired circular 20-session date
resamples. Keep all sectors on a date together. This measures sensitivity
to dependence in the observed sample. It does not capture the effect of
trying other research ideas on the same history. The aggregate and two
individual seeds must pass jointly.

For a given source and target, reset the six source inputs to their training
means while retaining the full model's other inputs and slopes. Measure
the absolute change in prediction and the change in squared error.
This can reveal reliance on a source. Correlated predictors can substitute
for one another, so these differences cannot establish causality. No pair
is selected for trading.

## Reproduce

After [setup](setup.md) with the original research inputs, use the official
[Colab runner](colab.md) for training. The single-use CPU study has a
one-hour timeout, 900-second retrieval reserve and 0.25-unit job limit.
Keep the original claim, ledger, archive and model files.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.training.supervised.sector_leads_data
.venv/bin/python -m rl_stocks.runtime.colab.sector_leads --cli-python "$COLAB_CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.sector_leads "artifacts/colab/$SESSION" --output "$REPORT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$REPORT"
```

The evaluation command accepts a verified session ID and a new output
path. Inspect the cleanup receipt, then use `--remove` only on verified
staging duplicates. The model comparison uses no issuer data, news or
holdings and cannot authorize any orders.
