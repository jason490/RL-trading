# Latest research statistics

Last source audit and last completed model comparison on December 26, 2026.
**No model has passed multi-seed and prospective confirmation.**
No trading approval. Owned Colab shutdown verified.

## Earnings release pairs · December 26, 2026

[Four companies and eight releases](earnings-identity-2026-12-26/README.md)
had ticker and exchange evidence by the assumed decision dates after
checking an earlier Apple filing. The [initial review](earnings-identity-2026-12-26/pairs.json)
keeps the gap visible. See the [supplement](earnings-identity-2026-12-26/supplement.json).
Only one [guidance pair](earnings-identity-2026-12-26/guidance.json)
concerned the same fiscal period. The [price field audit](earnings-identity-2026-12-26/price-fields.json)
found ticker-only identifiers in all 22 retained stock histories.
Price-series identity and first publication remain unverified. We retained 28 additional unique SEC
sources, reproduced all checks offline and found no redundant downloads.
No sentiment fit, performance metrics, trades or Colab usage for this audit.

## One-session and ten-session forecasts · December 26, 2026

**The ten-session model returned 43.28% versus 44.14% for one session
and 56.45% for holding.** It reduced squared forecast error by 1.62%
versus the historical mean of ten-session payoffs. All three seeds passed
the forecast requirement and failed the economic requirements. No model
advanced. These are retrospective training years, subject to survivorship
bias. No development or retired-test evaluation occurred.

Cumulative net returns from January 2, 2018 through December 2, 2020.
Each instrument starts with $100,000 in its own account. Overall returns
weight all 26 accounts equally. Stock and ETF columns average 22 stocks
and SPY, QQQ, IWM and DIA separately. Median excess compares each stock
with holding it in percentage points. Drawdown averages the maximum
drawdowns of the individual accounts. Costs are mean dollars per account.
Mean rows average the seed statistics.

| Forecast and seed | Overall | Stocks | ETFs | Median stock excess (pp) | Drawdown | Costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hold | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| One 11 | 43.86% | 45.75% | 33.50% | +0.57 | −36.11% | $2,420 | 11/22 |
| One 23 | 42.97% | 43.69% | 39.04% | −8.12 | −35.06% | $2,256 | 10/22 |
| One 37 | 45.59% | 46.30% | 41.68% | −3.08 | −36.76% | $2,488 | 10/22 |
| One mean | 44.14% | 45.25% | 38.07% | −3.54 | −35.98% | $2,388 | — |
| Ten 11 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ten 23 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ten 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ten mean | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | — |

The always-long curve coincides with the ten-session curve. A constant
request still incurs forced exits, protective fills, resizing and re-entry.
The 13.18-point shortfall to holding includes 10.64 points less overnight
P&L, 0.59 points more intraday P&L, 2.74 points more costs and 0.39 points
less dividend income. Rounded components may differ by 0.01 point.

The ten-session model requested long on all 57,408 decisions across
seeds. Cash ranked first 304 times and shorts 11 times. No alternative
cleared the switching requirement. One-session shorts contributed +0.67,
−0.40 and −0.16 points in seed order. Ten-session shorts contributed zero.
No seed earned positive net and short returns on either declining stock.
The ten-session deficit versus one session grew from 0.86 to 2.06 points
after excluding the best paired date.

The [frozen error audit](holding-horizon-2026-12-26/README.md#what-improved-in-the-forecasts)
found 3.01% lower squared error in ten-session direction averaged across
instruments and 0.12% higher error in differences within the same date.
This required no new training, credits or temporary files.

See the [protocol](../configs/experiments/holding_horizon.json),
[full comparison](holding-horizon-2026-12-26/README.md),
[monthly chart](holding-horizon-2026-12-26/returns.png),
[hashes, curves and gates](holding-horizon-2026-12-26/evaluation.json)
and [requests](holding-horizon-2026-12-26/requests.json).
The [earlier entry and peer studies](peer-payoffs-2026-12-26/README.md)
remain closed.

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

CPU session `rl-stocks-cpu-331e8d89028a` used 0.01 measured units,
0.004559 estimated. The ledger reached 42.347074 units. Colab showed
199.75 units remaining and no active sessions. [Cleanup](holding-horizon-2026-12-26/cleanup.json)
removed one verified duplicate upload of 16,453,852 bytes. The archive,
nine ensembles, datasets and ledger remain local.

Keep the horizon comparison closed. Test direct prediction of shared ten-session
payoffs across the panel as a separate hypothesis. A [sentiment study](../docs/sentiment.md) still requires
dated share-class links and broader event coverage.
The [original news probe](sentiment-coverage-2026-12-25/README.md)
returned zero articles from 14 queries. Preserve missingness. Test tone
incrementally against event presence only when data quality permits.
Keep the interrupted PPO/TRPO replay stopped and the retired test closed.
