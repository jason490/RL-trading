# Forecasting the first tradable overnight return · December 25, 2026

**Closed with zero passing seeds.** Separating overnight and daytime price
history raised cumulative net returns by 6.83 percentage points over the
daily model. Overnight forecasts deteriorated in all three years. The
improvement came from daytime performance, and the model still trailed
holding by 7.19 points. No sentiment features were used.

![Monthly returns and the paired difference between models](returns.png)

## Matched results

Each row averages 26 separate $100,000 accounts from January 2, 2018 through
December 2, 2020. Returns include modeled costs. The four ETFs were SPY,
QQQ, IWM and DIA. Drawdown is the mean of account maximum drawdowns.
Median excess measures each stock against its own buy-and-hold return in
percentage points. Mean rows average the three seed statistics.

| Approach | Overall | 22 stocks | 4 ETFs | Median excess | Drawdown | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — |
| Always long with mandatory exits | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Daily 11 | 38.19% | 37.01% | 44.64% | −7.41 | −36.95% | 7/22 |
| Daily 23 | 45.38% | 46.43% | 39.58% | −8.27 | −35.77% | 7/22 |
| Daily 37 | 43.73% | 44.11% | 41.68% | −9.01 | −36.56% | 6/22 |
| Daily mean | 42.43% | 42.52% | 41.97% | −8.23 | −36.43% | — |
| Separated 11 | 43.29% | 42.30% | 48.69% | −19.75 | −36.14% | 10/22 |
| Separated 23 | 54.42% | 54.23% | 55.46% | +3.17 | −34.85% | 11/22 |
| Separated 37 | 50.07% | 51.26% | 43.56% | −10.42 | −35.01% | 9/22 |
| Separated mean | 49.26% | 49.26% | 49.24% | −9.00 | −35.33% | — |

Stock returns trailed holding by 8.88 points on average. Even seed 23
trailed by 3.92 points, outside the two-point tolerance. ETFs beat holding
by 2.09 points on average, with two seeds ahead. The average drawdown
was 0.71 points smaller than holding. These training years have informed
earlier research and the retrospective panel can introduce survivorship bias.

## Where returns changed

| Mean excess over holding in points | Overnight | Intraday including fills | Dividends | Costs | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Daily | −18.77 | +8.25 | −1.16 | −2.33 | −14.02 |
| Separated | −18.78 | +16.79 | −2.83 | −2.38 | −7.19 |

The overnight difference between models was under 0.01 points. Intraday
performance improved by 8.54 points, offset in part by lower dividends.
These are accounting contributions on starting capital, rounded independently.
They do not identify which input caused the change.

| Mean net return within year | 2018 | 2019 | 2020 to Dec 2 |
| --- | ---: | ---: | ---: |
| Holding | −0.36% | 33.45% | 15.09% |
| Daily | −0.64% | 27.28% | 11.21% |
| Separated | 10.86% | 15.93% | 14.60% |

The model led in 2018 and missed much of the 2019 rally. Averaging across
accounts separately each year means these annual figures cannot be
compounded to reproduce the overall return.

## Short-side diagnostics

The separated model requested long exposure 61.49% of the time, cash
37.16% and short exposure 1.36%. Daily requested 83.59%, 16.13% and 0.29%
respectively. Actual holdings can change through mandatory exits.

| Seed | Daily short requests | Daily net short pp | Separated short requests | Separated net short pp | CVX total | XOM total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 102 | −1.44 | 257 | +2.28 | 20.29% | −26.46% |
| 23 | 33 | −0.10 | 251 | +3.29 | 19.72% | 2.89% |
| 37 | 29 | −0.17 | 271 | +6.99 | 15.16% | −39.94% |

Each seed had 19,136 decisions. Net short contributions average across
the entire panel. The last two columns show the separated model's total
returns for the only declining stocks. Its shorts made money on both
stocks in every seed, yet XOM lost money overall twice. Daily achieved
neither a positive total nor a positive short contribution on either stock.
The cohort is reporting-only and too small to support general conclusions.

## Forecast checks and decision

The [fixed protocol](../../configs/experiments/eligible_carry.json) used
seven daily features in both arms. Separated added 12 trailing overnight
and intraday measurements. The model chose requests using the full net
payoff from the next open to the following open. Separate outputs estimated
the incremental value of staying invested overnight. Orders placed after
today's close cannot earn tonight's gap from a new position.

| Reduction in pooled squared error | Seed 11 | Seed 23 | Seed 37 | Pooled mean | Years better |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overnight vs daily | −0.92% | −0.46% | −0.77% | −0.71% | 0/3 |
| Overnight vs historical mean | −1.74% | −1.06% | −1.62% | −1.47% | 0/3 |
| Full payoff vs daily | +0.32% | +0.38% | +0.50% | +0.40% | 2/3 |

Both overnight comparisons required a 1% reduction and two improved
years. Neither the predictive nor economic criteria passed for any seed
or the mean. The full payoff improvement does not rescue the hypothesis.
No threshold changes, checkpoint selection, 2021–2023 evaluation,
retired-test access or promotion followed.

## Reproduction and retention

The [method](../../docs/eligible-carry.md) and [evaluation](evaluation.json)
record the dataset, payload, protocol, model hashes, monthly curves,
predictions' aggregate errors and all gates. Training used revision
`3035298` on Colab CPU with Python 3.13.18. Each annual fit used only
previously released labels. The final decision for each symbol has a
realized trading result but lacks the following open for forecast scoring.

| Year | Earlier fit examples | Decisions per seed and arm | Scored forecasts |
| --- | ---: | ---: | ---: |
| 2018 | 45,734 | 6,526 | 6,526 |
| 2019 | 52,260 | 6,552 | 6,552 |
| 2020 | 58,812 | 6,058 | 6,032 |

All 18 ensembles of 16 ridge fits restored. The 459,264 scalar predictions
agreed within 1e−12 and all 344,448 requests across possible prior directions
matched. Two offline replays agreed. The holding path digest and always-long
results matched the [previous study](../payoff-distribution-2026-12-24/evaluation.json).

Session `rl-stocks-cpu-6788bb0648f9` stopped with zero active assignments.
Usage was 0.004135 estimated units and 0.00 measured at display precision.
The cumulative ledger reached 40.409375 units. Colab reported 199.99 left.
[Verified cleanup](cleanup.json) removed the 21,058,839-byte upload.
The temporary checkout was also removed. The archive, restored models,
ledger, input data and verified replay remain local.

## Concentration of the improvement

The [paired audit](concentration.json) found that **one trading date more
than explains the 6.83-point net gain over the daily model**. The separated
model improved on daily across 15 of 26 accounts when averaging the seeds.
The difference was positive in only 18 of 36 months.

| Separated minus daily, points | All dates | Excluding June 11, 2020 | Excluding June 2020 | Excluding five largest absolute daily differences |
| --- | ---: | ---: | ---: | ---: |
| Net, seed 11 | +5.10 | −4.15 | −3.03 | −4.88 |
| Net, seed 23 | +9.04 | −0.10 | −2.78 | −7.83 |
| Net, seed 37 | +6.34 | −5.56 | −9.25 | −14.39 |
| Net, seed mean | +6.83 | −3.27 | −5.02 | −5.44 |
| Intraday, seed mean | +8.54 | +2.32 | +0.04 | −6.98 |

The June 11 net difference was +10.10 points. Across 78 symbol and seed
pairs the separated model entered the day with 41 shorts and 37 flat
accounts. Daily had 61 longs and 17 flat. The separated model did better
in 68 pairs. The gap between the models was +3.88 points overnight and
+6.22 intraday before dividends and costs. All three seeds saw the same
market event, so agreement across seeds offers limited evidence here.

Over the full period, on the 554 occasions when daily requested long and
separated requested short, the net difference summed to +10.33 points.
On the 15,926 occasions when daily requested long and separated requested
cash it summed to −11.07 points. A request can follow different prior
positions, capital and stops. These sums include inherited exposure and
do not measure the isolated effect of switching directions.

The two biggest symbol differences were BAC and JPM. Averaging the other
24 symbols gave +0.84 points net. Averaging the other 20 stocks alone
gave −0.45 points. No observations were dropped from the study. Date
sensitivity subtracts observed contributions on initial capital and keeps
every later fill unchanged. Symbol sensitivity reweights the remaining
accounts equally. These are after-the-fact diagnostics, not simulated
strategies or selection rules.

Two replays reproduced the same audit. All six account path digests and
the holding digest matched the published evaluation. No training, Colab
use, new selection or evaluation outside training history occurred. The
74,455-byte duplicate draft was removed after checking all shared fields.

## Cross-stock forecasts

The [forecast audit](forecast-errors.json) found that separating the inputs
mainly helped estimate the movement shared across stocks. For the full
open-to-open target, the separated model slightly underperformed daily
inputs on the component that distinguishes stocks on the same date.

| Stock-only forecast | Reduction in shared squared error | Reduction in within-date squared error | Mean daily rank correlation |
| --- | ---: | ---: | ---: |
| Daily, full | −0.19% | +0.17% | 0.0103 |
| Separated, full | +0.61% | +0.15% | 0.0023 |
| Daily, overnight | −1.24% | +0.15% | 0.0410 |
| Separated, overnight | −2.44% | +0.27% | 0.0460 |

Each reduction compares with the eligible training means. Correlations
compare predicted and realized long-minus-short payoffs across the 22
stocks, averaging 735 dates equally and then the three seeds. The overnight
ranking was positive on average in each of nine seed-year combinations,
but overnight forecasts correlated −0.0077 with the preceding daytime
payoff and just +0.0108 with the full trade. Only four of nine seed-year
averages were positive for that last comparison. An overnight ranking alone
cannot justify changing the model's actions.

These small correlations are exploratory. The seeds share outcomes.
The audit reproduced every saved error total for both targets across all
26 symbols. A second run matched exactly and a 34,270-byte draft was
removed after its shared fields matched. All labels remained within training
history. No training, new trades or Colab usage occurred.
