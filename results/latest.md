# Latest research statistics

Updated December 24, 2026. **No model has passed multi-seed and prospective
confirmation.** The latest Colab CPU setup stopped before fitting. Shutdown was verified.
No model is approved for trading.

## Position payoff regression · December 24, 2026

The first [setup attempt](position-payoffs-2026-12-24/setup-failure.json)
stopped when the kernel connection closed during bootstrap. No training
worker was submitted. The controller confirmed termination and recorded
0.000833 estimated units, zero measured debit and 40.387614 cumulative
units. The [protocol](../configs/experiments/position_payoffs.json) remains
unchanged. Only idempotent setup commands can retry a closed connection.

## Supervised classifiers · December 22, 2026

The [last completed study](direction-classifiers-2026-12-22/README.md)
compared logistic regression and Extra Trees using three annual forward
folds within training history, January 2018 through December 2, 2020.
Each model used seven daily inputs. “+ SPY” adds five Zarattini features.
All eight comparisons failed. No classifier selected cash. Adding SPY
features increased short losses and reduced returns for every seed.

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

Returns are mean net totals across separate accounts. Drawdown is the
mean maximum drawdown. Decliners counts the two losing stocks with both
positive model return and positive short P&L. The classifiers used one fixed
fit per fold. No checkpoint selection or development evaluation occurred.
See the [monthly chart](direction-classifiers-2026-12-22/returns.png),
[all fold metrics and hashes](direction-classifiers-2026-12-22/evaluation.json)
and [protocol](../configs/experiments/direction_classifiers.json).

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

The latest study showed a 0.00-unit balance change. The ledger charged
0.002602 estimated units of the approved 0.25. Cumulative usage was
40.386782 units. On December 24 the ledger switched to [Colab account
limits](../docs/colab.md#compute-ledger-and-deadline) under standing user
authorization. The account reported 200.00 units and no active sessions.
The [interrupted PPO/TRPO replay](trpo-smoke-2026-11-08/remote-partial.json)
remains stopped.

The [cleanup record](direction-classifiers-2026-12-22/cleanup.json) covers
the archived rule outputs, verified duplicate removal and retained classifier
files. The next hypothesis is to predict net payoffs for holding or switching
positions, including costs and the option to stay in cash. Define a new
[protocol](../docs/research-loop.md#research-goal) before fitting. Keep the
retired test closed.
