# Direction classifiers on three annual training folds

**Neither model passed.** Logistic regression with daily inputs returned
50.65% against 56.45% for holding. Its ETF return beat holding by 21.76
percentage points, but it beat holding on only seven of 22 stocks. Adding
five SPY intraday features reduced its overall return by 46.33 points.
The Extra Trees mean across all seeds fell from 38.45% to −26.44%.

![Cumulative returns for both classifiers, with and without SPY features, versus holding](returns.png)

## Matched returns

The simulation covered January 2, 2018 through December 2, 2020. Each of
22 stocks and four ETFs started in a separate $100,000 account. Returns
include execution costs, corporate actions and short borrow. The table
reports mean net total returns and the mean of account maximum drawdowns.
The median compares each stock to holding that stock. The last column
counts declining stocks with both positive total return and positive short
P&L. Only CVX and XOM declined. We used that fact solely for reporting.
“+ SPY” adds the [five Zarattini inputs](../../docs/non-rl-models.md#feature-comparison).

| Model | Seed | Overall | Stocks | ETFs | Median stock excess (pp) | Drawdown | Stocks ahead | Decliners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | — | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Logistic | 11 | 50.65% | 47.33% | 68.90% | −22.06 | −42.46% | 7/22 | 0/2 |
| Logistic + SPY | 11 | 4.32% | 1.98% | 17.24% | −55.55 | −42.53% | 0/22 | 0/2 |
| Extra Trees | 11 | 34.09% | 35.51% | 26.25% | −19.76 | −42.16% | 2/22 | 0/2 |
| Extra Trees | 23 | 41.33% | 40.56% | 45.54% | −16.33 | −40.34% | 7/22 | 0/2 |
| Extra Trees | 37 | 39.94% | 41.01% | 34.06% | −16.13 | −41.41% | 5/22 | 0/2 |
| Extra Trees + SPY | 11 | −16.26% | −16.50% | −14.93% | −70.26 | −48.53% | 0/22 | 0/2 |
| Extra Trees + SPY | 23 | −26.02% | −24.26% | −35.70% | −75.17 | −51.89% | 0/22 | 0/2 |
| Extra Trees + SPY | 37 | −37.03% | −36.11% | −42.10% | −96.17 | −59.08% | 0/22 | 0/2 |

For context, [final SAC](../recurrent-offpolicy-fit-2026-10-31/README.md)
returned 57.64% on the same dates but had access to this period during
training. The classifiers made forward predictions from earlier labels.
These different fitting procedures preclude a direct model ranking.

## What changed

Each row represents 19,136 decisions. Year columns are mean returns measured
from each account's opening equity for that year. Positions carry across
years. The last year ends on December 2. Brier skill measures the relative
reduction in pooled probability error compared with each fold's historical
class frequencies. Positive is better. Short P&L is the mean contribution
to return in percentage points. Costs are per account and already included.

| Model | Seed | 2018 | 2019 | 2020 | Brier skill | Years better | Short requests | Short P&L (pp) | Costs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | — | −0.36% | 33.45% | 15.09% | — | — | — | — | — |
| Logistic | 11 | −3.23% | 26.84% | 19.36% | 0.171% | 2/3 | 1,247 | −1.73 | $6,311 |
| Logistic + SPY | 11 | −3.14% | 33.10% | −21.05% | −1.449% | 0/3 | 2,637 | −22.36 | $11,137 |
| Extra Trees | 11 | −2.16% | 27.82% | 4.89% | 0.182% | 2/3 | 353 | −4.17 | $3,475 |
| Extra Trees | 23 | −2.71% | 27.34% | 11.02% | 0.158% | 2/3 | 309 | −2.08 | $3,410 |
| Extra Trees | 37 | −2.01% | 28.97% | 8.25% | 0.152% | 2/3 | 285 | −1.88 | $3,322 |
| Extra Trees + SPY | 11 | −9.16% | 25.05% | −26.82% | −0.452% | 1/3 | 2,529 | −27.09 | $8,370 |
| Extra Trees + SPY | 23 | −6.33% | 20.27% | −34.20% | −0.640% | 1/3 | 2,418 | −30.31 | $7,844 |
| Extra Trees + SPY | 37 | −11.89% | 29.41% | −44.76% | −0.562% | 1/3 | 2,994 | −35.16 | $8,462 |

Cash was the best single-session outcome on 1,091 of 19,136 labeled
examples (5.70%). No classifier ever requested cash. The decision rule
picked the most probable class, ignoring the magnitude of a win or loss.
The label starts flat and closes that day, while the simulated account
can carry positions for 20 sessions. That mismatch deserves investigation.

The SPY inputs raised logistic short requests from 6.52% to 13.78%.
Short losses increased from 1.73 to 22.36 points. Across tree seeds,
short requests rose from 1.65% to 13.83% and average short losses rose
from 2.71 to 30.85 points. Long contributions also weakened. The largest
return divergence occurred in 2020. These comparisons apply to this daily
adaptation and these models. They cannot isolate the effect of any one
of the five inputs or establish the performance of an intraday strategy.

## Decision and reproducibility

The [fixed protocol](../../configs/experiments/direction_classifiers.json)
required at least 1% pooled Brier improvement and gains in two years.
Mean stock, mean ETF and median stock excess each had to reach −2 points
or better, with at most two points of extra drawdown. Added inputs also
had to improve skill and return over the paired daily model. No seed
passed either the predictive or economic criteria. Trees needed two of
three seeds. Logistic regression used one deterministic fit per fold.

All 24 fits ran on Colab CPU from clean revision `a2f6207` using Python
3.13.18. The training-only payload contains 32,188 labels starting in
2016. Each fit purged labels unavailable before the first prediction
and used its own training normalizer. The 2018, 2019 and 2020 folds
used 13,026, 19,552 and 26,104 fit examples and 6,526, 6,552 and 6,058
forward examples respectively. The SPY feature vector was available on
639 of 736 decision dates. Missing readings retained an explicit
availability flag. The panel is historically reused and subject to
survivorship and feed limitations.

We restored all 24 portable classifiers, matched native probabilities
within 1e-12 and reproduced every direction. Two offline replays agreed
on all eight path hashes, including 153,088 decisions, and reproduced
the original holding paths. The [evaluation](evaluation.json) includes
monthly returns, stock differences, both declining stocks, input and model
hashes, per-fold scores and usage. See [replay instructions](../../docs/non-rl-models.md#replay-the-completed-study).
There was no checkpoint search, RL retraining, development scoring,
retired-test access or trading promotion.

## Compute and cleanup

The authorized CPU study used an estimated 0.002602 of 0.25 units at
0.08 units/hour. The meter showed no balance change at its displayed
precision. The ledger charged the estimate, bringing the project to
40.386782 of 150 units. The account showed 200.00 units, zero active
assignments and zero hourly usage after verified shutdown. The previous
interrupted PPO/TRPO replay remained stopped.

The [cleanup inventory](cleanup.json) records an archive of 85 verified
fixed-rule files, plus removal of a redundant upload, bootstrap progress
copy and preliminary evaluation. Net logical storage fell by 73,308,996 bytes,
excluding the removed temporary checkout. Raw snapshots, model files,
the accepted download and metering records remain local. The historical
retrieval paths inside the temporary checkout pointed to the retained
`artifacts/colab/rl-stocks-cpu-cec8304baa48/` folder.

Close this comparison. Before any new training, define a separate supervised
study of expected net payoffs for maintaining or changing a position. Include
a cash alternative, current exposure and switching costs. Fix its horizon,
benchmarks and gates in advance. Leave the failed settings and retired test
untouched.
