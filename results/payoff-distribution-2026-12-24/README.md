# Predicting both payoff tails · December 24, 2026

**Closed with zero of three seeds passing.** The new daily model averaged
43.15% over January 2, 2018 through December 2, 2020. This beat the earlier
[downside study](../downside-risk-2026-12-24/README.md) by 11.17 percentage
points. The always-long control earned 43.28% and holding earned 56.45%.
The model requested long exposure on 99.80% of symbol sessions. Its improved
return came with 7.51 points more drawdown than the earlier downside model.

![Monthly cumulative returns and difference from the always-long control](returns.png)

## Continuous accounts

All figures use separate accounts starting at $100,000 with modeled trading
costs and no annual resets. Returns are cumulative. Drawdown averages the
maximum drawdown of each account. Stock excess is the median difference from
holding each of 22 stocks, in percentage points. ETFs are SPY, QQQ, IWM and DIA.

| Approach | Overall | Stocks | ETFs | Stock excess (pp) | Drawdown | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Volatility 11 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Volatility 23 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Volatility 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Daily 11 | 43.07% | 43.60% | 40.14% | −11.29 | −40.10% | 4/22 |
| Daily 23 | 42.90% | 43.41% | 40.14% | −13.08 | −39.28% | 5/22 |
| Daily 37 | 43.48% | 44.08% | 40.14% | −11.29 | −40.19% | 4/22 |
| Daily mean | 43.15% | 43.70% | 40.14% | −11.89 | −39.86% | — |

The volatility model reproduced the entire always-long path for every seed.
This control requests long each day under the same protection, whole-share
sizing and 20-session time limit as the learned policies. Holding buys once
and carries the position. Annual means below use opening equity for each
account each year.

| Approach | 2018 | 2019 | 2020 through Dec 2 |
| --- | ---: | ---: | ---: |
| Holding | −0.36% | 33.45% | 15.09% |
| Always long and volatility | −2.42% | 31.68% | 9.83% |
| Daily 11 | −2.42% | 31.45% | 9.96% |
| Daily 23 | −2.42% | 31.45% | 9.70% |
| Daily 37 | −2.42% | 31.45% | 10.22% |

## Forecast quality and actions

The [fixed study](../../configs/experiments/payoff_distribution.json) used
3,822 complete five-session observations per seed and input set. Error is
the sum of squared probability errors over all three classes on both sides.
Improvement is relative to the indicated forecast benchmark. Action counts
are daily requests over 19,136 symbol sessions per seed including the final
partial block.

| Daily seed | vs frequencies | vs volatility | Years better vs volatility | Cash | Short | Net short contribution (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 7.89% | 0.69% | 3/3 | 10 | 20 | −0.46 |
| 23 | 7.88% | 0.62% | 3/3 | 35 | 40 | −0.10 |
| 37 | 7.85% | 0.52% | 2/3 | 5 | 5 | −0.21 |

Across seeds, error fell by 7.87% against training frequencies and 0.61%
against volatility. Both comparisons required at least 1%. The daily model
trailed holding by 14.45 points on stocks and 7.00 on ETFs. Mean maximum
drawdown worsened by 3.81 points. Each exceeds the two-point tolerance.
Neither CVX nor XOM had positive net return and positive net short P&L in
any seed. These declining stocks were identified for reporting only.

## Why the return improved

In April 2020 the previous model declined long exposure on 326 five-session
blocks pooled across seeds. The new model did so once. Its mean cumulative
return rose from 4.10% in March to 16.16% in April, compared with 5.78% to
7.17% previously. Both the forecast target and the decision rule changed,
so this comparison cannot isolate the effect of either change.

Across all years, only 23 complete decisions requested cash or short across
the three daily seeds. A five-session long request from the same account
state would have beaten the model on 19 of those 23 decisions. The model
did at least three points better on three. The mean advantage of requesting
long was 3.21 points per flagged block. These overlapping comparisons have
a small sample size and cannot be added to reconstruct total returns.
The one-standard-deviation margin favored staying long under uncertainty.

## Reproducibility

Training revision `539a134` fixed the [method](../../docs/payoff-distribution.md).
Colab CPU on Python 3.13.18 trained 576 multinomial regressions for 18
ensembles. Annual fit/probe counts were 2,574/1,326, 3,900/1,300 and
5,200/1,196. All 137,592 averaged probability values, expected payoffs
and dispersions agreed with the restored models within 1e−12. All 22,932
paired requests agreed. Two replays reproduced the same [evaluation](evaluation.json)
including the 133,952 daily account decisions, monthly histories and
alternative-action audits. One fixed fit per fold was used with no
checkpoint search. Only historical training folds were scored, with no
development or retired-test evaluation. This study cannot establish
prospective profitability.

Session `rl-stocks-cpu-aadf2f85f53c` stopped with shutdown verified.
Colab displayed 199.99 units remaining and zero active assignments.
The measured debit rounded to 0.00 units. The ledger counted 0.003060
estimated units, reaching 40.405241 cumulative. [Cleanup](cleanup.json)
removed the verified 9,149,019-byte upload. The temporary checkout was
removed separately. Keep the archive, all ensembles, data and audit records.

## Where the return gap arose · December 25

The [accounting audit](exposure-attribution.json) independently reproduced
the daily-model and always-long paths. All 76,544 account sessions and
their holding comparisons reconciled to within $0.000001 each. Volatility
used the identical always-long paths. The [method](../../docs/pnl-bridge.md#attribution-for-the-frozen-payoff-distribution-study)
was committed as `a35edbd` before running the diagnostic.

| Difference from holding (points) | Overnight | Intraday including fills | Dividends | Extra costs | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always long, stocks | −11.07 | −0.03 | −0.47 | −2.74 | −14.30 |
| Always long, ETFs | −8.28 | +4.00 | +0.07 | −2.79 | −7.00 |
| Always long, all | −10.64 | +0.59 | −0.39 | −2.74 | −13.18 |
| Daily 11 | −11.29 | +1.08 | −0.40 | −2.77 | −13.38 |
| Daily 23 | −11.32 | +0.99 | −0.44 | −2.79 | −13.55 |
| Daily 37 | −10.40 | +0.56 | −0.39 | −2.75 | −12.98 |
| Daily mean | −11.00 | +0.88 | −0.41 | −2.77 | −13.30 |

For the always-long control, cash overnight after a holding-limit exit
accounted for −4.51 points and cash after protective fills for −4.60.
Days with both flags contributed +0.07 points separately. Differences in
overnight exposure while still long accounted for the balance. The 2020
portion through December 2 contributed −8.38 points to the total shortfall.

Those figures measure what happened on a single starting schedule. Removing
a trading rule would also change later inventory and equity. Before fitting
another model, check whether the shortfall persists when matched simulations
begin on different sessions within the first 20-session holding cycle.

## Start-date sensitivity

The [20 matched starts](entry-schedule.json) moved both accounts' first
execution through January 2–30, 2018. Each simulation ran through December
2, 2020. The [method](../../docs/pnl-bridge.md#sensitivity-to-entry-dates)
was fixed at `a42b581`. The original control reproduced exactly, and 377,780
symbol sessions reconciled to within $0.000001 each.

| Group | Always long | Holding | Mean gap (pp) | Range of gaps (pp) | Overnight (pp) | Starts behind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40.42% | 52.24% | −11.82 | −13.47 to −9.36 | −9.73 | 20/20 |
| Stocks | 41.71% | 54.16% | −12.46 | −14.53 to −9.33 | −10.08 | 20/20 |
| ETFs | 33.32% | 41.67% | −8.34 | −11.28 to −5.71 | −7.75 | 20/20 |

On average, the overnight gap included −4.14 points while flat after a
holding-limit exit and −4.26 after protective fills. Both categories were
negative in every start for both groups. The simultaneous-exit category
contributed +0.06 points overall. Extra costs accounted for −2.64 points,
dividends −0.35 and intraday differences +0.89.

This sensitivity check only covers the always-long diagnostic. Its windows
share most sessions. It cannot establish how an alternative policy would
perform or whether those missed moves were predictable. The original
three-seed result remains unchanged.
