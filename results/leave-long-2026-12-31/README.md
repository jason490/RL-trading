# Five-session leave-long ridge · December 31, 2026

**Seed 11 failed the historical screen.**
Control reproduction passed.
Window gates failed.
Rising-year gates passed.
The 2021–2023 comparison is exploratory. No promotion or orders.

[Methods](../../docs/leave-long-advantage.md) · [Protocol](../../configs/experiments/leave_long.json) ·
[Every ticker and side P&L](symbols.csv) · [Weights, decisions and rolling returns](evaluation.json)

The annualized target is a positive net return and at least five points above holding
in each group. Residuals subtract the strongest contribution from cumulative excess
on unchanged paths. Rolling windows include partial boundary months.

Mean maximum drawdown for stocks was 2.33 points worse than holding, exceeding the 2.00-point allowance.

## 2018–2020

Profitability and robustness goal missed.
Requests included 18,441 long, 197 cash and 498 short.

| Group | Annual net | Annual holding | Lead (pp) | Ex best day | Ex best month | Ex best year | Winning 12-month windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stocks | 16.90% | 16.99% | -0.09 | -5.66 (2020-09-03) | -4.68 (2020-09) | -1.94 (2020) | 13/25 |
| etfs | 19.66% | 14.14% | +5.52 | +18.82 (2020-09-03) | +16.91 (2020-04) | +4.58 (2020) | 25/25 |

Median stock excess was +2.01 points. Each account started with $100,000.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Switches | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 58.15% | 58.15% | +0.00 pp | -36.40% | -36.40% | $30 | — | 0.0 | 2 | 0 |
| Holding | etfs | 47.15% | 47.15% | +0.00 pp | -34.07% | -34.07% | $30 | — | 0.0 | 0 | 0 |
| Holding | all | 56.45% | 56.45% | +0.00 pp | -36.05% | -36.05% | $30 | — | 0.0 | 2 | 0 |
| Always long | stocks | 54.32% | 58.15% | -3.83 pp | -39.48% | -36.40% | $526 | +0.00 pp | 0.0 | 2 | 0 |
| Always long | etfs | 53.32% | 47.15% | +6.18 pp | -33.93% | -34.07% | $658 | +0.00 pp | 0.0 | 0 | 0 |
| Always long | all | 54.16% | 56.45% | -2.29 pp | -38.62% | -36.05% | $546 | +0.00 pp | 0.0 | 2 | 0 |
| Seven-feature ridge | stocks | 65.40% | 58.15% | +7.26 pp | -38.23% | -36.40% | $7930 | +2.96 pp | 76.5 | 2 | 1 |
| Seven-feature ridge | etfs | 71.86% | 47.15% | +24.71 pp | -36.83% | -34.07% | $7878 | +7.54 pp | 71.0 | 0 | 0 |
| Seven-feature ridge | all | 66.39% | 56.45% | +9.94 pp | -38.02% | -36.05% | $7922 | +3.67 pp | 75.7 | 2 | 1 |
| Leave-long ridge | stocks | 57.78% | 58.15% | -0.37 pp | -38.74% | -36.40% | $2617 | +1.96 pp | 29.0 | 2 | 1 |
| Leave-long ridge | etfs | 68.93% | 47.15% | +21.78 pp | -33.74% | -34.07% | $1539 | +1.55 pp | 16.0 | 0 | 0 |
| Leave-long ridge | all | 59.49% | 56.45% | +3.04 pp | -37.97% | -36.05% | $2451 | +1.90 pp | 27.0 | 2 | 1 |

| Year | Holding | Always long | Control | Candidate | Candidate excess | Rising |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2018 | -0.36% | -0.21% | 4.01% | -0.09% | +0.27 pp | `False` |
| 2019 | 33.45% | 33.77% | 20.62% | 32.47% | -0.97 pp | `True` |
| 2020 | 15.09% | 12.98% | 25.81% | 18.06% | +2.97 pp | `True` |

## 2021–2023

Profitability and robustness goal missed.
Requests included 18,752 long, 104 cash and 176 short.

| Group | Annual net | Annual holding | Lead (pp) | Ex best day | Ex best month | Ex best year | Winning 12-month windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stocks | 10.52% | 10.21% | +0.31 | +0.12 (2022-03-09) | -0.61 (2021-12) | -1.44 (2021) | 14/24 |
| etfs | 4.31% | 6.31% | -2.00 | -8.11 (2022-12-02) | -8.52 (2022-12) | -6.89 (2023) | 7/24 |

Median stock excess was +0.53 points. Each account started with $100,000.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Switches | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 32.63% | 32.63% | +0.00 pp | -32.91% | -32.91% | $30 | — | 0.0 | 3 | 0 |
| Holding | etfs | 19.47% | 19.47% | +0.00 pp | -27.71% | -27.71% | $30 | — | 0.0 | 0 | 0 |
| Holding | all | 30.60% | 30.60% | +0.00 pp | -32.11% | -32.11% | $30 | — | 0.0 | 3 | 0 |
| Always long | stocks | 30.83% | 32.63% | -1.80 pp | -34.24% | -32.91% | $401 | +0.00 pp | 0.0 | 3 | 0 |
| Always long | etfs | 12.69% | 19.47% | -6.78 pp | -31.25% | -27.71% | $413 | +0.00 pp | 0.0 | 0 | 0 |
| Always long | all | 28.04% | 30.60% | -2.56 pp | -33.78% | -32.11% | $403 | +0.00 pp | 0.0 | 3 | 0 |
| Seven-feature ridge | stocks | 7.12% | 32.63% | -25.50 pp | -35.13% | -32.91% | $17538 | -13.43 pp | 233.8 | 3 | 1 |
| Seven-feature ridge | etfs | -6.25% | 19.47% | -25.72 pp | -28.48% | -27.71% | $19555 | -13.99 pp | 281.2 | 0 | 0 |
| Seven-feature ridge | all | 5.06% | 30.60% | -25.54 pp | -34.10% | -32.11% | $17848 | -13.52 pp | 241.1 | 3 | 1 |
| Leave-long ridge | stocks | 33.71% | 32.63% | +1.08 pp | -34.09% | -32.91% | $1693 | +0.19 pp | 19.5 | 3 | 1 |
| Leave-long ridge | etfs | 13.04% | 19.47% | -6.43 pp | -32.24% | -27.71% | $815 | -0.57 pp | 8.8 | 0 | 0 |
| Leave-long ridge | all | 30.53% | 30.60% | -0.07 pp | -33.81% | -32.11% | $1558 | +0.07 pp | 17.9 | 3 | 1 |

| Year | Holding | Always long | Control | Candidate | Candidate excess | Rising |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2021 | 31.44% | 30.42% | 9.54% | 32.94% | +1.50 pp | `True` |
| 2022 | -8.01% | -8.81% | -2.96% | -10.27% | -2.26 pp | `False` |
| 2023 | 11.35% | 11.31% | 0.87% | 12.82% | +1.47 pp | `True` |

Zero-fee replay stayed closed.
