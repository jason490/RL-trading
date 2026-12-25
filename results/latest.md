# Latest research statistics

Updated December 25, 2026. **No model has passed multi-seed and prospective
confirmation.** The latest Colab CPU study completed and shutdown was
verified. No model is approved for trading.

## Start-date sensitivity · December 25, 2026

The always-long control trailed holding on both stocks and ETFs for
[all 20 starting dates](payoff-distribution-2026-12-24/README.md#start-date-sensitivity).
The mean gap was 11.82 points, including 9.73 overnight. These overlapping
training windows measure sensitivity to execution dates. No additional
training or Colab use occurred.

## Sentiment source check · December 25, 2026

The [coverage audit](sentiment-coverage-2026-12-25/README.md) returned no
articles in 14 Alpaca probes. Cached SEC indexes contained 1,588 potential
8-K filings for 21 of 22 current stock issuer candidates. Filing content,
timing and historical mappings remain unverified. No features or trading
results changed. The check used no Colab credits and retained only compact receipts.

## Execution audit · December 25, 2026

The [accounting audit](payoff-distribution-2026-12-24/README.md#where-the-return-gap-arose--december-25)
reproduced all 76,544 daily-model and always-long account sessions. Overnight
exposure accounted for 11.00 points of the daily model's 13.30-point deficit
to holding. Extra trading and borrow costs accounted for 2.77 points.
Overnight differences were the largest component in all three seeds.
This was a local replay of frozen models. No new training or Colab use occurred.

## Payoff distributions · December 24, 2026

The [three-seed study](payoff-distribution-2026-12-24/README.md) returned
**43.15% versus 56.45% for holding** over January 2, 2018 through December
2, 2020. The model requested long exposure 99.80% of the time. It trailed
the always-long control by 0.13 points and improved on the earlier
downside-only model by 11.17 points. All three seeds failed the predictive
and economic criteria. Probability error improved by 0.61% against
volatility alone, below the 1% requirement.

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

These are mean cumulative net returns across separate accounts. Stock excess
is the median difference from holding each stock. Each daily seed requested
shorts on 20, 40 and 5 of 19,136 symbol sessions respectively. All three
lost money on shorts. The volatility models requested long every day.
Neither declining stock had both positive total return and positive net
short P&L in any seed.

See the [monthly comparison](payoff-distribution-2026-12-24/returns.png),
[full metrics](payoff-distribution-2026-12-24/evaluation.json) and
[protocol](../configs/experiments/payoff_distribution.json). One fixed fit
per year and seed used earlier observations only. No checkpoint selection,
development evaluation or retired-test access occurred.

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

The CPU run used 0.003060 estimated units with 0.00 measured at display
precision. Cumulative usage reached 40.405241. Colab showed 199.99 units
remaining and no active sessions. [Cleanup](payoff-distribution-2026-12-24/cleanup.json)
removed 9,149,019 verified duplicate bytes and the temporary checkout.
All 18 ensembles and the archive remain available.

The distribution hypothesis is closed. Next assess whether information
available at the decision can predict the net value of carrying exposure
over the next *eligible* overnight period. Preserve the mandatory exits.
Require credible historical publication timing before using sentiment.
Keep the interrupted PPO/TRPO replay stopped and the retired test closed.
