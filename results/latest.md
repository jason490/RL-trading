# Latest research statistics

Last attempt and completed comparison on December 26, 2026.
**No model has passed multi-seed and prospective confirmation.**
No trading approval. Owned Colab shutdown verified.

## Entry cost comparison · December 26, 2026

Removing the extra entry margin improved every seed versus the
[closing inventory replay](peer-payoffs-2026-12-26/README.md#closing-inventory-replay).
Both models still trailed their original mean returns and holding. No
seed passed. These are cumulative net returns on the same separate
accounts from January 2, 2018 through December 2, 2020. Drawdown is
the mean of individual maximum drawdowns.

| Model | Overall | 22 stocks | 4 ETFs | Median stock excess (pp) | Drawdown | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Absolute 11 | 34.94% | 34.05% | 39.87% | −16.94 | −37.01% | $1,823 | 8/22 |
| Absolute 23 | 34.40% | 33.46% | 39.60% | −15.26 | −37.05% | $1,615 | 4/22 |
| Absolute 37 | 36.36% | 34.92% | 44.27% | −13.46 | −35.34% | $1,552 | 8/22 |
| Absolute mean | 35.24% | 34.14% | 41.25% | −15.22 | −36.47% | $1,663 | — |
| Peer 11 | 35.72% | 35.26% | 38.26% | −13.85 | −29.22% | $1,475 | 6/22 |
| Peer 23 | 24.73% | 26.32% | 16.03% | −23.08 | −36.15% | $1,393 | 5/22 |
| Peer 37 | 41.47% | 42.76% | 34.39% | −9.37 | −26.41% | $1,272 | 8/22 |
| Peer mean | 33.97% | 34.78% | 29.56% | −15.44 | −30.59% | $1,380 | — |

The fixed margin blocked 19.90% of flat decisions for absolute and
12.07% for peer after accounting for uncertainty. The training targets
already included about six basis points of round-trip fees and impact.
Shorts contributed −1.35, −0.05 and −0.12 points for absolute and zero
for peer. No seed earned positive total and short returns on either
declining stock. See the [protocol](../configs/experiments/flat_entry_replay.json),
[results](peer-payoffs-2026-12-26/README.md#entry-cost-comparison),
[monthly chart](peer-payoffs-2026-12-26/flat-entry.png) and
[all gates](peer-payoffs-2026-12-26/flat-entry.json). This replay used
the frozen models below. No new fit, selection or Colab usage occurred.

## Peer-relative payoff regression · December 26, 2026

The peer model averaged **37.55% versus 42.43% for absolute forecasts
and 56.45% for holding**. It ranked stocks slightly better, but its
within-date prediction errors were higher in every seed and year.
All three seeds failed both the forecast and economic requirements.
Subtracting the strongest day's contribution leaves a 5.91-point deficit
to the absolute model.

These are cumulative returns after modeled costs on January 2, 2018 through
December 2, 2020. Each instrument starts in a separate $100,000 account.
The four ETFs are SPY, QQQ, IWM and DIA. Drawdown averages the worst
peak-to-trough loss in each account. Median excess compares each stock
with holding that same stock, in percentage points. Mean rows average
seed statistics. The retrospective panel can introduce survivorship bias.

| Approach | Overall | 22 stocks | 4 ETFs | Median excess | Drawdown | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — |
| Always long with mandatory exits | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Absolute 11 | 38.19% | 37.01% | 44.64% | −7.41 | −36.95% | 7/22 |
| Absolute 23 | 45.38% | 46.43% | 39.58% | −8.27 | −35.77% | 7/22 |
| Absolute 37 | 43.73% | 44.11% | 41.68% | −9.01 | −36.56% | 6/22 |
| Absolute mean | 42.43% | 42.52% | 41.97% | −8.23 | −36.43% | — |
| Peer 11 | 35.79% | 35.00% | 40.14% | −21.26 | −38.06% | 3/22 |
| Peer 23 | 38.43% | 38.11% | 40.14% | −12.55 | −40.22% | 4/22 |
| Peer 37 | 38.43% | 38.11% | 40.14% | −12.55 | −40.22% | 4/22 |
| Peer mean | 37.55% | 37.08% | 40.14% | −15.45 | −39.50% | — |

Across 57,408 peer decisions, shorts ranked first once and were never
requested. Cash ranked first 42.35% of the time. The model requested
long 97.14% of the time and switched direction only nine times.
Absolute requested shorts 102, 33 and 29 times, contributing −1.44,
−0.10 and −0.17 points. Neither model achieved positive net returns
with profitable shorts on either declining stock. Reporting only.

See the [report](peer-payoffs-2026-12-26/README.md),
[monthly curves](peer-payoffs-2026-12-26/returns.png),
[model and data hashes, returns and gates](peer-payoffs-2026-12-26/evaluation.json),
[request counts](peer-payoffs-2026-12-26/requests.json) and
[protocol](../configs/experiments/peer_payoffs.json). Each year used only
earlier released training labels. No checkpoint selection, development
evaluation or retired-test access occurred.

## Earnings source pilot · December 25, 2026

The [document audit](sentiment-coverage-2026-12-25/README.md#earnings-exhibit-pilot)
found four earnings exhibits among 12 original filings for AAPL, AMT,
AMZN and APD in 2018 Q1. All six clock mentions concerned calls or
replays. First publication and historical listing links remain unverified.
All 16 documents reproduced offline. Sentiment remains disabled and no
new model or Colab session ran.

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

The [interrupted attempt](peer-payoffs-2026-12-26/interruption.json)
had no retrievable models. The account fell by 0.23 units. The ledger
conservatively counted 1.923252 units through verification of inactivity.
The recovery consumed 0.004446 estimated units and 0.00 measured at display
precision. The ledger reached 42.337074 units. Colab showed 199.76 units
remaining and no active sessions. [Cleanup](peer-payoffs-2026-12-26/cleanup.json)
and the earlier interruption review removed 32,902,859 duplicate upload
bytes in total. The archive and all 18 models remain available.

Close the entry comparison. The one-day targets assume full liquidation
regardless of inventory. Next investigate a longer horizon that measures
the value of maintaining a position under the existing mandatory exits.
Preserve the previous failures, the interrupted PPO/TRPO replay and
retired-test isolation.
