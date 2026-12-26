# Latest research statistics

Last attempt and completed comparison on December 26, 2026.
**No model has passed multi-seed and prospective confirmation.**
No trading approval. Owned Colab shutdown verified.

## Closing inventory replay · December 26, 2026

Both variants failed in every seed. Using actual closing inventory as the
prior direction cut mean costs but left the peer model requesting cash
94.78% of the time. The [replay](peer-payoffs-2026-12-26/README.md#closing-inventory-replay)
used the six frozen models below on the same 2018–2020 training accounts.
Holding returned 56.45% overall, 58.15% on stocks and 47.15% on ETFs,
with −36.05% mean maximum drawdown.

| Closing inventory variant | Overall | 22 stocks | 4 ETFs | Median excess (pp) | Drawdown | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Absolute 11 | 20.79% | 21.51% | 16.80% | −36.79 | −34.62% | $766 | 6/22 |
| Absolute 23 | 20.99% | 22.69% | 11.63% | −28.77 | −32.11% | $614 | 3/22 |
| Absolute 37 | 22.72% | 25.17% | 9.25% | −33.69 | −29.48% | $503 | 5/22 |
| Absolute mean | 21.50% | 23.12% | 12.56% | −33.08 | −32.07% | $628 | — |
| Peer 11 | 6.91% | 7.12% | 5.78% | −33.33 | −10.81% | $165 | 3/22 |
| Peer 23 | 4.38% | 4.13% | 5.78% | −46.65 | −9.41% | $121 | 3/22 |
| Peer 37 | 7.26% | 7.53% | 5.78% | −43.78 | −7.71% | $120 | 2/22 |
| Peer mean | 6.18% | 6.26% | 5.78% | −41.25 | −9.31% | $135 | — |

Only absolute seed 11 requested shorts, 48 times with a −0.90-point
contribution. No seed had positive total and net short results on either
declining stock. The [fixed protocol](../configs/experiments/inventory_replay.json),
[metrics](peer-payoffs-2026-12-26/inventory-replay.json) and
[chart](peer-payoffs-2026-12-26/inventory-returns.png) preserve the
comparison. No new fitting, checkpoint selection or Colab usage.

## Reentry audit · December 26, 2026

The [inventory check](peer-payoffs-2026-12-26/README.md#requests-after-mandatory-exits)
found 2,980 peer reentries after 2,980 mandatory exits. Using the actual
flat position as prior would have requested cash on 2,955 of those dates
at the observed states. Two local replays agreed. No new training or usage.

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

Both peer and inventory comparisons are closed. Before another fit,
measure how much of the switching threshold reflects fees already included
in the simulated payoffs. Keep all prior failures, the interrupted PPO/TRPO
replay stopped and the retired test closed.
