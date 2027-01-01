# Five-session leave-long interaction ridge · December 31, 2026

**Seed 11 passed the historical screen.**
Control reproduction passed.
Parent candidate reproduction passed.
Window gates passed.
Rising-year gates passed.
The 2021–2023 comparison is exploratory. No promotion or orders.

[Methods](../../docs/leave-long-advantage.md) · [Protocol](../../configs/experiments/leave_long_interaction.json) ·
[Parent protocol](../../configs/experiments/leave_long.json) · [Every ticker and side P&L](symbols.csv) · [Weights, decisions and rolling returns](evaluation.json)

The model appends one fold-standardized product of `volatility_20` and `ema_50_ratio`
to the seven daily features under the unchanged `open-hold-v1` contract and alpha-1 penalty.
The annualized target is a positive net return and at least five points above holding
in each group. Residuals subtract the strongest contribution from cumulative excess
on unchanged paths. Rolling windows include partial boundary months.

## 2018–2020

Profitability and robustness goal missed.
Requests included 18,444 long, 186 cash and 506 short.

| Group | Annual net | Annual holding | Lead (pp) | Ex best day | Ex best month | Ex best year | Winning 12-month windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stocks | 16.71% | 16.99% | -0.28 | -6.74 (2020-09-03) | -5.85 (2020-09) | -1.92 (2020) | 14/25 |
| etfs | 20.64% | 14.14% | +6.50 | +20.87 (2020-04-07) | +18.90 (2020-04) | +4.58 (2020) | 25/25 |

Median stock excess was +0.24 points. Each account started with $100,000.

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
| Interaction ridge | stocks | 57.04% | 58.15% | -1.11 pp | -38.35% | -36.40% | $2703 | +1.17 pp | 30.0 | 2 | 1 |
| Interaction ridge | etfs | 72.97% | 47.15% | +25.82 pp | -33.74% | -34.07% | $1832 | +4.69 pp | 20.0 | 0 | 0 |
| Interaction ridge | all | 59.49% | 56.45% | +3.04 pp | -37.64% | -36.05% | $2569 | +1.71 pp | 28.4 | 2 | 1 |

| Year | Holding | Always long | Control | Leave-long | Candidate | Candidate excess | Rising |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2018 | -0.36% | -0.21% | 4.01% | -0.09% | 0.33% | +0.69 pp | `False` |
| 2019 | 33.45% | 33.77% | 20.62% | 32.47% | 32.14% | -1.30 pp | `True` |
| 2020 | 15.09% | 12.98% | 25.81% | 18.06% | 18.02% | +2.93 pp | `True` |

## 2021–2023

Profitability and robustness goal missed.
Requests included 18,770 long, 98 cash and 164 short.

| Group | Annual net | Annual holding | Lead (pp) | Ex best day | Ex best month | Ex best year | Winning 12-month windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stocks | 10.62% | 10.21% | +0.42 | +0.72 (2022-12-02) | +0.31 (2022-12) | +0.26 (2022) | 19/24 |
| etfs | 5.74% | 6.31% | -0.57 | -4.18 (2022-12-02) | -4.72 (2022-12) | -2.90 (2023) | 10/24 |

Median stock excess was +1.19 points. Each account started with $100,000.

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
| Interaction ridge | stocks | 34.08% | 32.63% | +1.46 pp | -33.46% | -32.91% | $1452 | +0.99 pp | 16.3 | 3 | 1 |
| Interaction ridge | etfs | 17.61% | 19.47% | -1.86 pp | -30.46% | -27.71% | $1035 | +1.38 pp | 11.5 | 0 | 0 |
| Interaction ridge | all | 31.55% | 30.60% | +0.95 pp | -33.00% | -32.11% | $1388 | +1.05 pp | 15.6 | 3 | 1 |

| Year | Holding | Always long | Control | Leave-long | Candidate | Candidate excess | Rising |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2021 | 31.44% | 30.42% | 9.54% | 32.94% | 31.37% | -0.08 pp | `True` |
| 2022 | -8.01% | -8.81% | -2.96% | -10.27% | -7.45% | +0.56 pp | `False` |
| 2023 | 11.35% | 11.31% | 0.87% | 12.82% | 11.54% | +0.19 pp | `True` |

Deterministic repeat 23 passed the screen = True.
Deterministic repeat 37 passed the screen = True.

## Zero-fee replay (reporting only)

Replays frozen candidate weights with `fee_bps = 0.0` and `impact_bps = 2.0` after passing the screen.

| Window | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018–2020 | stocks | 58.10% | 58.17% | -0.07 pp | -38.31% | -36.41% | $1925 | 30.0 |
| 2018–2020 | etfs | 73.77% | 47.16% | +26.61 pp | -33.72% | -34.07% | $1268 | 20.0 |
| 2018–2020 | all | 60.51% | 56.47% | +4.04 pp | -37.60% | -36.05% | $1824 | 28.4 |
| 2021–2023 | stocks | 34.57% | 32.64% | +1.93 pp | -33.41% | -32.91% | $1005 | 16.3 |
| 2021–2023 | etfs | 17.96% | 19.48% | -1.52 pp | -30.43% | -27.71% | $698 | 11.5 |
| 2021–2023 | all | 32.01% | 30.61% | +1.40 pp | -32.95% | -32.11% | $958 | 15.6 |
