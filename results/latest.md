# Latest research statistics

Updated December 24, 2026. **No model has passed multi-seed and prospective
confirmation.** The latest Colab study completed and both owned sessions
were verified stopped. No model is approved for trading.

## Position payoff regression · December 24, 2026

The [three-seed comparison](position-payoffs-2026-12-24/README.md) tested
five-session predictions on forward folds within training history from
January 2018 through December 2, 2020. All seeds failed. Average return
trailed holding by 11.31 percentage points. Forecast error exceeded the
position-only control by 0.94%. The model requested cash on 4.54% of days.
Short positions lost an average of 3.26 points per account.

| Model | Net return | Stocks | ETFs | Median stock excess (pp) | Drawdown | Stocks ahead | Decliners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Position mean | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 | 0/2 |
| Forest 11 | 46.53% | 48.47% | 35.86% | −14.22 | −32.34% | 8/22 | 0/2 |
| Forest 23 | 47.65% | 50.47% | 32.14% | −13.66 | −32.63% | 9/22 | 0/2 |
| Forest 37 | 41.25% | 45.85% | 15.99% | −23.45 | −36.33% | 8/22 | 0/2 |
| Forest mean | 45.14% | 48.26% | 28.00% | −17.11 | −33.77% | — | — |

Returns are net cumulative averages across separate accounts. Decliners
counts the losing stocks with positive model return and positive short P&L.
Each seed used one fixed fit per year. There was no checkpoint selection or
development scoring. See the [monthly chart](position-payoffs-2026-12-24/returns.png),
[full metrics](position-payoffs-2026-12-24/evaluation.json) and
[protocol](../configs/experiments/position_payoffs.json).

The [earlier classifiers](direction-classifiers-2026-12-22/README.md) also
failed on these dates. Adding SPY intraday inputs reduced their returns.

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

The [first bootstrap](position-payoffs-2026-12-24/setup-failure.json)
stopped before training. The replacement completed all nine fits. Together
they used 0.005399 estimated units and 0.00 measured units at display
precision. Cumulative recorded usage is 40.392181. The account reported
200.00 units and no active sessions under [Colab limits](../docs/colab.md#compute-ledger-and-deadline).
The interrupted PPO/TRPO replay remains stopped.

[Verified cleanup](position-payoffs-2026-12-24/cleanup.json) saved 20,443,076
logical bytes plus the temporary checkout. Retain the nine models and
failed study. The [error breakdown](position-payoffs-2026-12-24/error-components.json)
shows that differences between instruments accounted for 67.54% of the
additional squared error versus the control. All nine fits were worse on
that component. Close this family. Next assess a distinct downside-risk
forecast against a volatility baseline while keeping the retired test closed.
