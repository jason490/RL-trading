# Latest research statistics

Updated December 24, 2026. **No model has passed multi-seed and prospective
confirmation.** The latest Colab CPU study completed and shutdown was
verified. No model is approved for trading.

## Downside risk · December 24, 2026

The [three-seed study](downside-risk-2026-12-24/README.md) returned **31.98%
versus 56.45% for holding** on forward folds within training history from
January 2, 2018 through December 2, 2020. Mean maximum drawdown improved
3.70 points. All seeds failed both forecast and return criteria. The daily
model reduced probability error by 0.53% versus volatility alone, below
the 1% minimum. Each year had one fixed fit per seed and approach.
No checkpoint selection, development scoring or retired-test access occurred.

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

These are mean cumulative net returns across separate accounts. Stock excess
is the median difference from holding each stock. The daily model requested
shorts on 10, 5 and 0 of 19,136 symbol sessions per seed. The volatility
model requested none. Neither declining stock produced both positive total
return and positive short P&L for any seed.

The [monthly chart](downside-risk-2026-12-24/returns.png) shows a large
gap during the 2020 rebound. The [decision audit](downside-risk-2026-12-24/long-alternative.json)
found that staying long did better in 60.76% of the daily model's flagged
blocks. See [all metrics](downside-risk-2026-12-24/evaluation.json) and
[fixed criteria](../configs/experiments/downside_risk.json).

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

The completed CPU run used 0.004239 estimated units and 0.01 measured units.
Cumulative recorded use reached 40.402181. Colab reported 199.99 units
remaining and zero active assignments under [Colab limits](../docs/colab.md#compute-ledger-and-deadline).
The [cleanup receipt](downside-risk-2026-12-24/cleanup.json) records two
verified duplicates removed, saving 9,008,677 bytes. The temporary checkout
was also removed. All 18 ensembles and their archive are retained.

Close this hypothesis. Before another fit, assess whether a joint forecast
of gains and losses can address missed upside while accounting for costs.
Keep the interrupted PPO/TRPO replay stopped and the retired test closed.
