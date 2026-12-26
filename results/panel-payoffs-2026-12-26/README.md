# Daily panel forecasts · December 26, 2026

**No seed passed.** Ridge earned 48.37%, Extra Trees earned 43.28%
and holding earned 56.45%. Ridge's relative advantage depended heavily
on one day. Extra Trees ranked long highest on every date, before any
switching requirement. Close the comparison without extending training
or tuning the threshold.

![Cumulative returns and paired differences](returns.png)

## Matched trading results

Cumulative net returns from January 2, 2018 through December 2, 2020
on 22 stocks and SPY, QQQ, IWM and DIA. Each instrument starts with its
own $100,000. Accounts are equally weighted. Drawdown averages their
individual maximum drawdowns. Median excess compares each stock with
holding that stock in percentage points. Mean rows average the seed
statistics. The always-long and Extra Trees curves coincide.

| Model and seed | Overall | Stocks | ETFs | Median stock excess (pp) | Drawdown | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ridge 11 | 50.44% | 50.52% | 49.97% | −6.93 | −40.45% | $2,818 | 6/22 |
| Ridge 23 | 51.38% | 51.45% | 51.04% | −5.17 | −40.45% | $2,781 | 9/22 |
| Ridge 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ridge mean | 48.37% | 48.61% | 47.05% | −7.80 | −40.46% | $2,791 | — |
| Extra Trees 11 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Extra Trees 23 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Extra Trees 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Extra Trees mean | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | — |

## What changed

Ridge requested cash on June 8–11, 2020 for seed 11 and June 9–12
for seed 23. Both requested long on the remaining 732 sessions.
Seed 37 and every tree ensemble requested long on all 736 sessions.
Ridge ranked shorts first 7, 5 and 3 times by mean forecast. None
cleared the switching requirement. No short P&L occurred. Neither
model had a profitable short and a positive total return on either
declining stock. This diagnostic had no role in selection.

The average daily contribution on June 11 explains 4.81 points of
the 5.09-point cumulative ridge lead. Subtracting that contribution
leaves 0.27 points using unrounded numbers. This accounting diagnostic
retains subsequent trades and compounding. It does not simulate skipping
the day. The preregistered test subtracts the strongest date for the
tree candidate, leaving a 6.54-point deficit to ridge and zero gain
against always long. Relative to holding, ridge lost 8.71 points
overnight, gained 3.71 intraday and lost 2.76 to additional costs
and 0.32 to lower dividend income.

## Forecasts and decision criteria

The [protocol](../../configs/experiments/panel_payoffs.json) compared
squared error on the ten-session long minus short payoff. A positive
percentage means lower error. Aggregate squared errors before computing
relative reductions. The prior uses the mean of eligible training outcomes.

| Seed | Ridge vs prior | Trees vs prior | Trees vs ridge | Years beating both | Trees minus ridge (pp) | After best day removed (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | +2.964% | −0.539% | −3.610% | 0 | −7.16 | −10.10 |
| 23 | +3.590% | −0.006% | −3.730% | 1 | −8.11 | −9.65 |
| 37 | +3.987% | −0.169% | −4.329% | 1 | 0.00 | 0.00 |
| Pooled | +3.514% | −0.238% | −3.889% | 1 | −5.09 | −6.54 |

| Probe year | Eligible dates | Scored dates | Trading dates | Ridge vs prior | Trees vs prior |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 1,750 | 251 | 251 | +2.167% | −1.097% |
| 2019 | 2,001 | 252 | 252 | +6.130% | +6.388% |
| 2020 | 2,253 | 223 | 233 | +3.547% | −0.760% |

Both predictive and economic criteria failed. Ridge nearly matched ETF
holding on average but missed the stock and drawdown targets. It was
the prespecified comparator. No candidate advanced. The overlapping
ten-session outcomes, survivor panel and reused training years make
the results exploratory. No development evaluation, retired-test access,
checkpoint selection or promotion occurred.

## Verification and retention

The [evaluation](evaluation.json) includes hashes, monthly curves,
paired sensitivity, all seeds, forecasts' error totals and account metrics.
Training ran on Colab CPU with Python 3.13.18 at revision `beca3cd`.
Nine ridge ensembles and nine tree ensembles contain 144 ridge fits and
4,608 trees respectively. Independent restoration matched all 8,832
scalar mean forecasts within 1e−12 and all 13,248 prior-state decisions
exactly. Two [offline replays](../../docs/panel-payoffs.md#offline-verification)
agreed. Buy-and-hold and always-long path hashes matched previous controls.

Session `rl-stocks-cpu-71fc63b7effb` was verified stopped. At displayed
precision the balance change was zero. The ledger charged 0.003694
estimated units and reached 42.350768 cumulative units. The account
showed 199.75 units and zero assignments. [Cleanup](cleanup.json)
verified 932 upload members and removed 8,831,304 duplicate bytes.
The archive, 18 models, immutable payload and receipts remain local.
The temporary checkout and chart preview were removed.

## Overlapping outcomes

The [forecast sensitivity check](overlap.json) restored the same 18
ensembles. It recomputed the original directional squared errors for
all 726 completed targets per seed. It did not change any trades.

Each row compares a forecast with its eligible historical mean. Positive
values indicate lower squared error. The June column excludes the 11
outcomes whose entry through exit interval includes June 11, the largest
daily contributor to ridge's return lead. The last column removes the
11 outcomes touching April 6, the date associated with the largest
combined squared error savings in both models and every seed. These are
separate checks. Both dates are in 2020.

| Model | All dates | Positive offsets | Exclude June 11 | Exclude April 6 |
| --- | ---: | ---: | ---: | ---: |
| Ridge 11 | +2.96% | 8/10 | +2.72% | −1.61% |
| Ridge 23 | +3.59% | 9/10 | +3.36% | −1.37% |
| Ridge 37 | +3.99% | 10/10 | +3.79% | −1.28% |
| Ridge pooled | +3.51% | 9/10 | +3.29% | −1.42% |
| Extra Trees 11 | −0.54% | 4/10 | −0.59% | −3.26% |
| Extra Trees 23 | −0.01% | 7/10 | −0.03% | −2.75% |
| Extra Trees 37 | −0.17% | 6/10 | −0.15% | −2.54% |
| Extra Trees pooled | −0.24% | 5/10 | −0.26% | −2.85% |

Taking every tenth start date gives ten offsets with 72 or 73 observations
each. Within an offset consecutive targets meet at an exit and entry open.
Across offsets the windows overlap, so the ten scores are dependent.
A large move can enter every offset. The April date was identified after
observing errors. Its removal is a stress check, with no causal claim about
a single day's forecast or estimate of future performance.

The apparent forecasting and trading advantages concentrated in different
windows. Both checks support closing this family. A future study should
measure sensitivity to extreme outcomes before extending training and
keep the original net account metrics for evaluation. The audit used
no Colab session and retained only the compact JSON alongside the code.
