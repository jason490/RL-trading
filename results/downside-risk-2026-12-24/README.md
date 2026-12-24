# Downside risk study · December 24, 2026

**Closed after all three seeds failed.** Over January 2, 2018 through
December 2, 2020, the daily model returned 31.98% on average. Holding the
same symbols returned 56.45%. Mean maximum drawdown improved by 3.70 points.
The seven daily inputs helped relative to volatility alone, but the forecast
improvement fell short of the minimum and returns trailed holding by 24.47
points. No checkpoint search, development scoring or retired-test access
took place.

![Cumulative returns for four matched approaches](returns.png)

## Returns after trading costs

Each account started with $100,000 and carried positions across the three
annual folds. Entries below are arithmetic means of separate net cumulative
returns. Drawdown is the average of account maximum drawdowns. Stock excess
is the median difference in percentage points from holding each of 22 stocks.
The four ETFs are SPY, QQQ, IWM and DIA. The always-long control requests
full exposure with the simulator's stops, exits and holding limit.

| Approach | Overall | Stocks | ETFs | Stock excess (pp) | Drawdown | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Volatility 11 | 25.93% | 27.59% | 16.84% | −27.98 | −35.99% | 2/22 |
| Volatility 23 | 25.30% | 26.98% | 16.02% | −27.98 | −35.34% | 0/22 |
| Volatility 37 | 25.11% | 26.62% | 16.84% | −27.98 | −35.47% | 1/22 |
| Volatility mean | 25.45% | 27.06% | 16.57% | −27.98 | −35.60% | — |
| Daily 11 | 30.33% | 32.72% | 17.21% | −24.59 | −33.74% | 2/22 |
| Daily 23 | 33.55% | 31.84% | 42.99% | −20.57 | −31.00% | 1/22 |
| Daily 37 | 32.06% | 34.98% | 16.02% | −20.57 | −32.32% | 2/22 |
| Daily mean | 31.98% | 33.18% | 25.40% | −21.91 | −32.35% | — |

| Mean account return for each interval | 2018 | 2019 | 2020 through Dec 2 |
| --- | ---: | ---: | ---: |
| Holding | −0.36% | 33.45% | 15.09% |
| Always long | −2.42% | 31.68% | 9.83% |
| Volatility | −2.48% | 31.09% | −3.09% |
| Daily | −2.77% | 30.93% | 2.18% |

Annual means use each account's opening equity for that year. Compounding
those means would give different weights from the continuous account paths.

## Forecasts and actions

Each seed covered the same 3,822 complete five-session blocks across symbols.
Of these, 518 had long losses of at least 3% relative to cash when starting
flat. Each model predicted two probabilities, one for each side. The table
shows the relative decrease in joint squared probability error and how many
of those long losses the daily model flagged.

| Daily seed | vs training frequency | vs volatility | Years better vs volatility | Flagged losses | Cash days | Short days | Short contribution (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 2.13% | 0.67% | 3/3 | 53/518 | 1,197 | 10 | −0.11 |
| 23 | 1.28% | 0.41% | 3/3 | 60/518 | 1,282 | 5 | −0.33 |
| 37 | 1.70% | 0.51% | 2/3 | 62/518 | 1,322 | 0 | 0.00 |

The mean error reduction was 1.70% against training frequencies and 0.53%
against volatility. The [protocol](../../configs/experiments/downside_risk.json)
required at least 1% against both. The model gained 6.53 points over
volatility and lost 11.30 points against always long. Mean stock and ETF
excess were −24.97 and −21.74 points. Both missed the −2 point minimum.

Days count requests across 19,136 symbol sessions per approach and seed.
Volatility requested no shorts. Neither CVX nor XOM had both positive net
return and positive net short P&L under any seed. This subset was identified
after the fact for reporting only.

## Which opportunities did the model miss?

The [paired audit](long-alternative.json) starts from the model's actual
inventory at each complete block where it requested cash or short. A copy of
that account requests long for the same five sessions. The difference uses
the same starting equity, prices, stops and costs. The copy is discarded
after each block. This isolates an immediate decision and leaves the
original future positions unchanged.

| Daily seed | Blocks flagged | Long did better | Model ahead by ≥3 points | Mean long advantage |
| --- | ---: | ---: | ---: | ---: |
| 11 | 241 | 149 | 53 | 1.68% |
| 23 | 257 | 156 | 62 | 1.51% |
| 37 | 264 | 158 | 62 | 1.49% |

Across 762 decisions, the long alternative did better 60.76% of the time
and earned 1.56 percentage points more on average. Of those decisions,
326 began in April 2020, when the long advantage averaged 2.79 points.
From March to April month-end the daily model's cumulative return rose
from 5.78% to 7.17%, while holding rose from 12.12% to 24.90%. These
observations overlap across seeds and symbols. They cannot be summed to
calculate a portfolio gain. The two sets of loss counts use different
starting inventories and comparisons.

A forecast of large losses leaves the magnitude of possible gains unspecified.
The next research question is whether a learned joint forecast of upside and
downside can distinguish the two in advance. Keep the failed thresholds
frozen. Reuse of these market years limits the strength of any inference.

## Evidence and retention

The [method](../../docs/downside-risk.md) describes the data cutoff, resampling
and reproduction. Fit/probe counts were 2,574/1,326, 3,900/1,300 and
5,200/1,196. Colab CPU on Python 3.13.18 produced 18 ensembles from 576
binary fits. All 45,864 native probabilities agreed with restored predictions
within 1e−12. All decisions matched. Two evaluations reproduced the same
[metrics and monthly paths](evaluation.json), including the final single
session omitted from forecast scoring.

Session `rl-stocks-cpu-0bc1478c567a` stopped and shutdown was verified.
Estimated use was 0.004239 units. The measured debit was 0.01 units, bringing
cumulative recorded use to 40.402181. Colab showed 199.99 units remaining
and zero active assignments. The [cleanup receipt](cleanup.json) covers
9,008,677 duplicate bytes removed after verification. The isolated checkout
was also removed. Keep the downloaded archive, all 18 models, inputs, ledger,
acceptance and failure evidence.
