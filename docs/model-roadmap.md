# Model research roadmap

Start with the [latest results](../results/latest.md) and follow the
[research protocol](research-loop.md#research-goal). The question is whether
a model can match or beat holding the same stocks and ETFs after costs
on new dates. The [85-stock replay](../results/stock-transfer-2026-12-26/README.md)
was encouraging for separated ridge, especially on declines. It used
familiar dates and the model lagged on its original stocks. Neither panel
can provide independent confirmation.

## Current plan · December 29

The [sector and execution audit](../results/sector-diagnostics-2026-12-29/README.md)
found 30.68 mandatory exits per additional stock and only 7.63 changes of
requested direction. Step 3 tests [whole-trade policy trees](policy-trees.md)
on fixed 20-session cycles. Steps 3 and 4 [closed on December 30](../results/policy-trees-2026-12-30/README.md).
All seeds failed. Only four of 11 sector winners carried over to other
stocks. The [sector forecast comparison](../results/sector-leads-2026-12-30/README.md)
found 0.82% higher squared error with other sectors. Keep this hypothesis
closed. The [22-stock transfer](../results/expanded-transfer-2026-12-30/README.md)
is complete: all six frozen models trailed holding on the 20 full-history
names. The [execution-gap replay](../results/execution-gap-2026-12-30/README.md)
found that the 20-session exit accounts for most of the always-long
deficit versus holding. The [open-hold comparison](../results/open-hold-compare-2026-12-30/README.md)
then versioned a contract without that forced exit. Seed 11 failed the
declared screen: the supervised ridge beat holding on 2018–2020 net
return and missed the ETF drawdown gate, and PPO trailed holding. The
hypothesis is closed without seeds 23 or 37.
The [drawdown-exposure screen](../results/drawdown-exposure-2026-12-31/README.md)
cut risk and missed the return gates. The
[SPY-context screen](../results/spy-context-2026-12-31/README.md) also
failed seed 11. Both hypotheses are closed without seeds 23 or 37.
The [frozen 2026 observation](../results/current-year-observation-2026-12-31/README.md)
replays those development weights on completed current-year sessions and
cannot select a model.
The [hold-or-switch screen](../results/hold-switch-2026-12-31/README.md)
kept the seven-feature ridge and changed only the action. Seed 11 beat
holding on the 2018–2020 mean and failed the stock drawdown and 2019
rising-year gates. The hypothesis is closed without seeds 23 or 37.
The [latest-year observation](../results/latest-year-observation-2026-12-31/README.md)
replays those frozen weights, including hold-or-switch, on completed
2026 sessions through December 30 and cannot select a model or choose
the next hypothesis.
The [short-permission screen](../results/short-permission-2026-12-31/README.md)
kept the seven-feature ridge and allowed a short only after completed
short-forecast labels had a negative mean return. Seed 11 trailed
holding on 2018–2020 and failed the declared gates. The hypothesis is
closed without seeds 23 or 37.
The [leave-long study](leave-long-advantage.md) failed on stock drawdown despite
a 3.04-point total lead. The registered
[interaction follow-up](../results/leave-long-interaction-2026-12-31/README.md)
then passed all 2018–2020 historical screen gates (stock drawdown gap 1.95
points, +3.04 points overall excess) and beat holding overall on exploratory
2021–2023 (31.55% versus 30.60%), while still missing the stricter +5-point
annualized profitability goal on stocks. Prospective confirmation on fresh
unseen sessions remains required before any promotion. Keep historical
fitting data through November 2023 only.
The [forward observation](../results/forward-shadow-2026-12-30/README.md)
remains separate. The [Section 8 rewrite](../results/structural-rewrite-2026-12-30/README.md)
and [usage docs](../results/post-rewrite-docs-2026-12-30/README.md) are
engineering evidence. Current commands are in
[CLI usage](cli.md).

The [separated ridge comparison](../results/directional-choice-2026-12-27/README.md)
leads the recent matched simulations on mean return. Its three-seed average beat
holding on 61 of 85 additional stocks (71.8%). All three seeds beat holding on
40 of those stocks (47.1%). These are proportions of stocks over a single
period. They do not estimate the probability of a winning trade. On the
original panel the average maximum drawdown was 2.56 points worse than
holding. Most of the lead came from
[one market event](../results/monthly-excess-2026-12-28/README.md).

| Order | Work | Evidence required to continue |
| --- | --- | --- |
| 1 | Restore [forward observation](shadow-inference.md) for the nine previously frozen PPO/SAC models | Verify their original inputs, immutable weights, executable prices and actual receipt times. Keep all nine, skip missed dates, and wait for 126 settled sessions before review. This historical comparison is separate from candidate confirmation. |
| 2 | Audit the difference between requesting a direction and executing it | Attribute costs, crossovers, protective exits and mandatory exits on the existing paths. Locate where a different learned objective could help. Close the diagnosis without fitting or adjusting the existing margin. |
| 3 | Test one independent learned decision model if that audit supports it | Fix training inputs, cost treatment, trials and thresholds before fitting on Colab. Compare with the frozen separated model, cash, always long and matched holding. Require results to survive the strongest day and month, the stock and ETF gates, median stock excess and drawdown limits. |
| 4 | Check transfer and timing | Test frozen weights on the 85 other stocks. Report stock breadth, performance by year, net short contribution and actual forecast errors. A failed development comparison ends that hypothesis. |
| 5 | Confirm any qualifying candidate on new dates | Freeze all seeds and a new prospective registration. Repeated development history cannot establish how the model trades today. Keep the retired test closed and preserve every stop. |

Keep [strategy features](strategy-inputs.md) isolated by family. The
EMA/SMI and SwingTrend studies failed. Noise bands need aligned five-minute
data. The current frozen models receive no news. [Sentiment](sentiment.md)
requires verified company identity, original publication times and sufficient
historical coverage before a separate comparison. Track missing inputs and
unusual values as data warnings. To tell whether accuracy has deteriorated,
compare recorded predictions with subsequently observed outcomes.

### Execution and sector audit

[Verified on December 30](../results/sector-diagnostics-2026-12-29/README.md).
Thirty-one of roughly 37 flat closes per additional stock followed the
holding limit on average. The policy switched requested direction fewer
than eight times. Leave the mandatory exit intact. A penalty on voluntary
reversals alone misses the main source of flat closes. Investigate whether
a model can learn when retaining market exposure improves the contribution
over holding across many dates. Keep the strongest day and month checks.

## Earlier plan · December 28

1. **Check whether the model can flag its own errors.** [Completed](../results/forecast-reliability-2026-12-28/README.md)
   with little advantage over predicting long. Use frozen
   separated ridge forecasts on the original stocks, ETFs and 85 extra
   stocks. Compare accuracy when the existing margin is cleared versus
   when it is missed. Recheck outside June because the [largest gain](../results/monthly-excess-2026-12-28/README.md)
   was unusually concentrated. Do not tune the margin on these results.
2. **Test one new learned forecast.** [Closed with 0/3 passing seeds](../results/payoff-trees-2026-12-28/README.md).
   Skip step 3 for these trees. Compare a shallow bagged regressor
   with the original separated ridge and an expanding historical mean.
   Predict the difference in executable long and short payoffs per
   instrument. Keep features, annual folds and resamples fixed. The
   [previous tree study](../results/session-trees-2026-12-28/README.md)
   predicted the probability of a large loss, a different question.
   Register model parameters and data hashes before starting a CPU fit.
   Require at least 1% less squared error versus both controls, lower
   error in two years and a positive advantage after omitting any one
   date and separately the strongest month. Apply jointly to the mean
   and at least two of three seeds. Close a failure without tuning.
3. **Trade only in simulation after a forecast pass.** Preserve the
   long-or-short decision rule. Compare net returns with ridge, always
   long, cash and matched holding, including stock, ETF, median and
   drawdown gates. Check dependence on the strongest month. Report the
   additional stocks and short-side outcomes separately. No promotion
   based on reused market dates.
4. **Check new sources independently.** Start with the [lagged VIX risk comparison](downside-risk.md#lagged-implied-volatility)
   using a fixed realized-volatility control and paired loss labels.
   [Closed with 0/3 passing seeds](../results/vix-risk-2026-12-29/README.md).
   [Strategy measurements](strategy-inputs.md)
   remain inputs only. Revisit noise bands when matched intraday bars
   exist. Keep news disabled until [publication and issuer checks](sentiment.md)
   pass. Compare missingness alone before testing tone.
5. **Confirm on new dates.** Only a qualified frozen candidate proceeds
   to [prospective shadow evaluation](#6-prospective-confirmation).
   Record data gaps, drift and actual forecast misses as outcomes
   arrive. An uncertainty estimate alone cannot detect overfitting.

## Sequence and decisions

| Step | Status | Deliverable | Decision |
| --- | --- | --- | --- |
| 1. Robust regression | [Closed, 0/3 passed](../results/robust-panel-2026-12-26/README.md) | Compare Huber with ridge on the same panel forecasts | Close if gains vanish when a single event is removed or economic gates fail |
| 2. EMA/SMI | [Closed, 0/3 passed](../results/ema-smi-2026-12-27/README.md) | Matched ridge fits with and without six daily inputs | Retain only if predictive and economic checks both pass |
| 3. SwingTrend | [Closed, 0/3 passed](../results/swingtrend-2026-12-27/README.md) | Causal confirmed swings, pivot age and distances | Reject any backfilled pivot or unverified timestamp before fitting |
| 4. News and earnings | [Price link unresolved](../results/earnings-identity-2026-12-27/README.md) | Point-in-time source audit followed by a separate feature study if admissible | Keep text disabled while publication or instrument identity is uncertain |
| 5. Ensemble | [Skipped for these four models](../results/indicator-overlap-2026-12-27/README.md) | Combine complementary learned forecasts using earlier out-of-fold predictions | Skip if no independently credible pair or if errors are redundant |
| 6. Prospective shadow | Awaiting qualified model | Frozen predictions and matched returns on fresh dates, without orders | Review after 126 settled sessions, preserving all failures |

## Shared experiment design

* Lock one hypothesis, exact dataset and code identities, features, costs,
  baseline, fit schedule, evaluation window and pass criteria before each
  comparison. Keep the other inputs fixed. Save final fits only for the
  supervised comparisons. Close a failed question before testing the next
  independent one. Never stack unsuccessful changes.
* Use expanding annual training folds for 2018, 2019 and 2020 through
  December 2. Fit scaling and models only on outcomes available before
  each fold. Remove overlapping labels at boundaries. Keep the original
  22 stocks and four ETFs as separate accounts, with the same initial
  capital, order timing, fees, borrow, stops and 20-session limit.
* For each feature comparison require lower pooled directional squared
  error than the unchanged predictor and eligible past mean, with both
  advantages in at least two years. Require a net improvement over the
  control even after removing its strongest paired session. Follow the
  [development thresholds](research-loop.md#development-targets) on the
  mean and at least two of seeds 11, 23 and 37. Report downside P&L
  separately without selecting on future declines.
* Use short CPU jobs in Colab for these small models. Check kernel,
  balance and rate, enforce finite study limits, meter every minute,
  retain verified models and confirm owned shutdown. Reuse saved paths
  and report only compact deltas during monitoring. Publish every result
  in [the index](../results/README.md) and remove verified duplicate staging.
  The retired test stays closed. Reused development dates are exploratory.

## 1. Robust regression

The [fixed experiment](../configs/experiments/robust_panel.json) isolates
the influence of large residuals. Keep the original 2,497 date rows,
10-session outcomes, 16 block draws per seed and the same L2 penalty.
Train two arms across three years and three seeds, restoring all 18
exports. Check the fitted gradient and reproduce the original ridge
control. Measure forecast gains against both references after removing
all entry-to-exit windows touching each possible session. Check net
performance against ridge and always-long separately. The CPU job has
a 0.25-unit ceiling and a one-hour timeout including retrieval.

## 2. EMA/SMI

Use the seven daily inputs as the control. Add only the [six verified
measurements](strategy-inputs.md) to a matched one-session ridge model.
Build both arms from identical historical bar prefixes, including the
same warmup. Verify the existing control paths before scoring any new
ones. Record the two schemas independently. A later study can test
interaction with separated overnight features if this comparison succeeds.

## 3. SwingTrend

First reproduce point-by-point swing state on growing prefixes. Require
the same outputs when later bars are appended or altered. Use confirmation
time for a change of trend even when the turning point predates it.
Compare to the unchanged daily control in a separate trial. Avoid adding
intraday noise bands until matched five-minute histories are available.

## 4. News and earnings

Resolve [source gaps](sentiment.md) before scoring sentiment. Check issuer
and share class, first publication, revisions, matched fiscal periods,
duplicates and coverage by symbol and date. Distinguish unavailable news
from neutral coverage. Lock a minimum coverage requirement and test a
missingness-only control before attributing improvements to text.

## 5. Ensemble

Inspect paired forecast errors on earlier folds. For eligible models with
complementary errors, test a fixed equal-weight forecast on comparable
payoff units first. Use only out-of-fold predictions if learning a
combiner. Compare with each individual control using identical trades
and costs. Record disagreements, turnover and concentration by stock
and market period. Indicators never place trades.

## 6. Prospective confirmation

Freeze the model, preprocessing, portfolio, benchmarks, data availability
rules, review dates and failure criteria before observing a new session.
Use the [shadow workflow](shadow-inference.md) with a compatible predictor
and a separate campaign identity. Log input freshness, missing sessions,
forecast dispersion and distribution drift. Set thresholds on earlier
data only. Report cumulative net excess, drawdown, breadth and short
contribution. Any retuning requires fresh dates. No order execution or
automatic promotion follows from this plan.

## Follow-up on missed overnight moves

The [exposure breakdown](../results/exposure-timing-2026-12-27/README.md)
motivates one fixed comparison before any further fit. Use the paired daily
and separated forecasts from the [same original study](../results/eligible-carry-2026-12-25/README.md).
The daily model here shares that study's resamples. Its paths differ from
the one-session ridge control in the later feature experiments.

1. Restore annual exports, verify their normalizers and predictions, and
   reproduce all six controls, always long and matched holding.
2. [Exclude voluntary cash](../configs/experiments/directional_choice.json)
   from both sets of learned forecasts. Start with long as the prior.
   Switch only when the opposite predicted payoff exceeds the prior by
   more than six basis points plus one paired standard deviation.
   Keep protective exits, holding limits, costs and all other rules.
3. Require an overnight gain over each original and net gains over
   the original and always long, including after excluding the best
   paired date from each difference. Keep subsequent fills unchanged
   for this sensitivity calculation. Require both arms to meet the
   stock, ETF, median and drawdown targets on average and in two of
   three seeds. Declining stocks remain reporting-only.
4. Close a failure without tuning thresholds. Even a pass would need a
   new predictive hypothesis and fresh confirmation. This comparison
   cannot override earlier forecast failures.

Run from the root with the verified datasets and archived models.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.directional_choice
```

### Transfer check for both action sets

The [original comparison](../results/directional-choice-2026-12-27/README.md)
failed. Preserve that decision. Use the same seeds and original annual
fits, daily and separated, with and without voluntary cash. Replay all
85 additional stocks on the [existing calendar](../configs/experiments/stock_transfer.json).
Require each original panel path and each additional holding path to
match, including the earlier separated model's three transfer paths
with cash enabled. Keep the original 26-symbol market inputs. Report
all 12 cells, monthly returns, drawdown, positive total and short
contributions on declining stocks, and the proportion of stocks beating
holding after averaging across seeds. This checks dependence on the
stocks used for fitting. Dates are shared, so it cannot prove the
models will generalize to other periods. No tuning or promotion.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.directional_transfer
```

## Next investigation after the transfer check

The [85-stock results](../results/directional-choice-2026-12-27/README.md#transfer-to-85-additional-stocks)
show higher average returns, weaker protection on declining stocks and
gains concentrated in 2020. Keep the failed action comparison closed.
Prioritize these steps in order.

1. **Locate drawdowns.** Replay the existing paired paths without fitting.
   For each account identify its own peak and subsequent trough. Compare
   matched holding over that same interval. Report contributions from
   long and short inventory, overnight moves, daytime moves, dividends
   and costs on both stock panels and the original ETFs. Separately
   quantify how much excess accrued before 2020. Do not label a future
   peak, trough or declining stock as a model input.
2. **Test whether risk is predictable.** [Closed with 0/3 passing seeds](../results/session-risk-2026-12-27/README.md).
   The [tree follow-up](../results/session-trees-2026-12-28/README.md)
   also failed with one passing seed. The [breadth comparison](../results/breadth-risk-2026-12-28/README.md)
   failed with zero passing seeds. Keep all three out of sizing. If losses are concentrated in a
   common period, evaluate a learned one-session downside forecast against
   a past-only constant and a volatility-only model. Use net executable
   payoffs for both sides and retain earlier folds for training. This is a
   different target from the [five-session classifier](downside-risk.md).
   Register the loss measure, minimum improvement, controls and folds before
   allocating Colab. Stop if forecast gains depend on a single event or
   fail to persist across years and seeds.
3. **Evaluate sizing only after predictive success.** Compare learned
   size adjustments to a fixed exposure control with identical directions,
   costs, protections and dates. Preserve the two-point drawdown allowance,
   stock and ETF requirements, short reporting and multi-seed checks.
   Require independent prospective confirmation for any surviving model.
   Leave sentiment and order submission disabled.

## Monthly concentration of trading gains

Use the existing 36 month endpoints of all four original and additional
stock comparisons. The original group includes all four ETFs. Use
January 2018 through December 2, 2020 with December 2020 partial. Take
first differences of cumulative model excess over matched holding.
Retain the original equal initial capital and all subsequent positions.
Count positive months, calendar quarters and overlapping twelve-month
windows. Remove the largest one and three monthly contributions, the
strongest calendar quarter, March 2020 and all of 2020 separately.
These are arithmetic sensitivity checks on fixed paths. They cannot
estimate a new path without the excluded trades. Report every seed and
the average path. No parameter search, new fit or promotion.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.monthly_excess
```

### June attribution

On the two frozen separated ridge long-or-short panels check all
22 sessions in June 2020. Choose each panel's largest daily excess
after averaging across the three seeds, then report all seeds on that
common date and over the month. Reconcile the original account and
passive hashes and the published monthly contributions. Separate marked
net long and short gains from holding movements. Report how many accounts
were short at the previous close, requested shorts, earned short profits
and led holding. Subtract the single largest and three largest June
contributions from the full result without changing any later fills.
These are descriptive calculations only.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.june_excess
```

### Majority short inventory

For each separated long-or-short policy and seed, select every session
when more than half of the panel held short positions at the preceding
close. Use the 26 original and 85 additional instruments independently.
Always keep the original inventory, positions and matched holding paths.
Compare complete daily contributions across all instruments in the panel,
even the remaining long accounts. Sum within each seed and average the
three totals, counting a seed with no qualifying days as zero. Report
the full set, then exclude June 11 and separately all June 2020 dates.
This is a fixed description of a rare event, with no search over cutoffs
or change to execution.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.short_clusters
```

## Forecast reliability

Use all 16 paired predictions from each frozen annual separated ridge
fit. A forecast is decisive if the absolute mean long-minus-short payoff
exceeds the ensemble standard deviation of that difference plus six
basis points. This is exactly when both possible prior positions imply
the same direction. Score the sign of the predicted mean even when the
policy would retain its prior request. Count ties separately and give
neither side a win on a tie. Compare against always predicting the long
side on the same observations. Report results separately by predicted
side, year, seed and panel, then repeat excluding labels touching June
2020 at entry or exit. Do not fit or choose any thresholds.

Use the original [open-to-open labels](eligible-carry.md#what-can-be-predicted).
Reconstruct complete pairs from flat with costs for all 111 instruments.
Check every original payoff against the frozen dataset. Omit the last
entry without an observed exit. These forecast checks cannot measure
the profitability of a continuous account.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.forecast_reliability
```

## Payoff tree comparison

The [registered study](../configs/experiments/payoff_trees.json) keeps the
[original separated inputs and outcomes](eligible-carry.md) for 22 stocks
and four ETFs. Fit one squared-error regression tree per 20-session
block resample. Limit depth to four levels of splits, require 500
training observations per leaf and average all 16 trees equally. Each
seed has one final ensemble for each execution year. Reuse the corresponding
ridge training data, normalizer and bootstrap samples without refitting
ridge. Compare with the long-minus-short training mean available before
the first prediction in the year.

The prediction is a payoff difference. A correct sign means the higher
of two net payoffs from flat was predicted correctly. It can still be
a loss. Report short calls and correct signs for all three predictors.
Require the [original forecast criteria](#earlier-plan--december-28) on
19,110 labeled rows per seed. Remove labels when either entry or
scheduled exit touches an excluded date or month. Apply both references
jointly, averaging paired squared errors across seeds for the mean check.
Close a failure before any continuous simulation. No exposure changes,
further features, later splits or checkpoint selection in this study.

Use the existing official CLI interpreter and one metered Colab CPU job
with the default Python check, a one-hour timeout, 900-second retrieval
reserve and 0.25-unit job limit. Recheck all nine portable model exports
and their native predictions, verify shutdown and retain a cleanup receipt.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.runtime.colab.payoff_trees --cli-python "$COLAB_CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.payoff_trees "artifacts/colab/$SESSION" --output "$REPORT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$REPORT"
```

Use the recorded session ID and a new dated evaluation path. Review the
cleanup audit before repeating its command with `--remove`.

### Payoff forecast error attribution

Replay the failed payoff trees and matched ridge forecasts. Subtract
the eligible training mean from prediction and target. For each date
split both into their panel mean and the residual for each instrument.
The two components' squared errors sum to the original error. Within
each component compare squared prediction movement away from history
with twice its product with the realized deviation. The latter must
exceed the former to improve on history. Reconcile each fold's totals
to the published losses. Report all 26 instruments, the original 22
stocks alone and the full panel excluding entries or exits in March
2020. No scale fitting, trade changes or model selection.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.payoff_tree_errors
```
