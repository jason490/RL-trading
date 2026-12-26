# Latest research statistics

Updated December 26, 2026. The December 25 attempt was reconciled on
December 26. Last completed comparison on December 25. **No model has passed multi-seed and prospective confirmation.**
No trading approval. Colab shutdown verified.

## Interrupted peer comparison · December 26, 2026

The [first attempt](peer-payoffs-2026-12-26/interruption.json) lost the
controller before model retrieval. Both arms and all seeds have unavailable
metrics. The server now shows zero sessions. The account fell 0.23 units
to 199.76. The ledger conservatively counted 1.923252 units through
verification, reaching 42.332627. The verified duplicate upload was removed.
The [reviewed recovery](../docs/peer-payoffs.md#interrupted-attempt-and-recovery)
retains the original protocol and adds a remote expiry timer.

## Earnings source pilot · December 25, 2026

The [document audit](sentiment-coverage-2026-12-25/README.md#earnings-exhibit-pilot)
found four earnings exhibits among 12 original filings for AAPL, AMT,
AMZN and APD in 2018 Q1. All six clock mentions concerned calls or
replays. First publication and historical listing links remain unverified.
All 16 documents reproduced offline. Sentiment remains disabled and no
new model or Colab session ran.

## Cross-stock forecast audit · December 25, 2026

The [stock rankings](eligible-carry-2026-12-25/README.md#cross-stock-forecasts)
showed little ability to predict the complete trade. The separated model
averaged 0.0023 rank correlation for the full payoff versus 0.0103 for daily.
The stronger 0.0460 overnight correlation fell to 0.0108 when those forecasts
were compared with full payoffs. No new fitting or Colab use occurred.

## Concentration audit · December 25, 2026

The [paired replay](eligible-carry-2026-12-25/README.md#concentration-of-the-improvement)
found a 10.10-point advantage on June 11, 2020 alone. Subtracting that
date's observed net difference leaves **−3.27 points** versus daily,
negative in every seed. Subtracting June's intraday contribution leaves
only 0.04 points of intraday improvement. These diagnostics preserve the
original fills. No new training or Colab usage occurred.

## Forecasting the first tradable overnight return · December 25, 2026

Separating overnight and intraday price history improved the mean return
from **42.43% to 49.26%**, below **56.45% for holding**. The gain came
from daytime performance. Overnight prediction error rose 0.71% against
daily inputs and 1.47% against historical means. All three seeds failed.
The model beat ETF holding by 2.09 points on average and trailed stock
holding by 8.88 points.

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

The separated model requested shorts on 257, 251 and 271 of 19,136
symbol sessions. Net short contributions were +2.28, +3.29 and +6.99
points respectively. Of two declining stocks, 1, 2 and 1 finished positive
with profitable shorts. Daily counts were 0, 0 and 0. Reporting only.

See the [study](eligible-carry-2026-12-25/README.md),
[monthly chart](eligible-carry-2026-12-25/returns.png),
[dataset and model hashes, curves and gates](eligible-carry-2026-12-25/evaluation.json)
and [fixed protocol](../configs/experiments/eligible_carry.json).
Each annual ensemble used only previously available labels. There were
no training steps to select, development scoring or retired-test access.
The [previous audit](payoff-distribution-2026-12-24/README.md#start-date-sensitivity)
found an overnight shortfall across 20 starting dates.

## Sentiment source check · December 25, 2026

The [coverage audit](sentiment-coverage-2026-12-25/README.md) returned no
articles in 14 Alpaca probes. Cached SEC indexes contained 1,588 potential
8-K filings for 21 of 22 current stock issuer candidates. Only the four-company
pilot above has been checked at the document level. No features or trading
results changed. The check used no Colab credits and retained only compact receipts.

## Last completed RL development comparison · 2026-10-31

Seed 11, reused 2021–2023 development history. Each return is the mean net total
return after modeled costs across 22 stock and four ETF simulations, each run
separately. Drawdown is the mean of each simulation's maximum drawdown. Stock
excess is the median difference from holding in percentage points. The last
column counts declining stocks with both positive policy return and positive
short P&L, for reporting only.

| Model | Checkpoint | Steps | Overall | Stocks | ETFs | Stock excess | Drawdown | Profitable shorts on decliners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | Matched | — | 30.60% | 32.63% | 19.47% | 0.00 | −32.11% | — |
| SAC | Selected | 10,000 | 32.31% | 35.44% | 15.13% | +1.80 | −32.54% | 0/3 |
| SAC | Final | 100,000 | 30.01% | 32.70% | 15.25% | −2.70 | −33.87% | 1/3 |
| GRU-SAC | Selected | 10,000 | 31.28% | 34.28% | 14.81% | −2.30 | −32.60% | 0/3 |
| GRU-SAC | Final | 100,000 | 12.92% | 13.93% | 7.33% | −16.91 | −33.23% | 0/3 |
| Recurrent PPO | Selected | 40,000 | 21.81% | 23.08% | 14.81% | −8.99 | −34.59% | 1/3 |
| Recurrent PPO | Final | 100,000 | 18.48% | 21.77% | 0.43% | −5.24 | −35.10% | 0/3 |

The [GRU-SAC screen](recurrent-offpolicy-2026-10-31/README.md) failed and closed
before seeds 23 and 37. SAC's early lead over holding disappeared by 100,000
steps. Repeated selection on this period can exaggerate performance. One seed
cannot establish stability. The [saved comparison](recurrent-offpolicy-2026-10-31/acceptance.json)
contains the dataset and protocol hashes, all checkpoint curves and group metrics.

## Compute, cleanup and next action

The CPU run used 0.004135 estimated units and 0.00 measured at display
precision. Cumulative usage reached 40.409375. Colab showed 199.99 units
remaining and no active assignments. [Cleanup](eligible-carry-2026-12-25/cleanup.json)
removed the 21,058,839-byte duplicate upload. The temporary checkout was
removed. All 18 ensembles and the archive remain available.

The overnight hypothesis is closed. For earnings, verify historical
listing links before expanding collection. For the next price-only study,
compare a model trained on within-date stock differences with a matched
absolute-payoff control. Require consistent improvements beyond a single
date and keep all existing return and drawdown criteria. Keep the interrupted
PPO/TRPO replay stopped and the retired test closed.
