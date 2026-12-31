# Hold-or-switch screen · December 31, 2026

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%.
The hold-or-switch candidate returned 62.29%.
Candidate ETF mean drawdown was -33.45% versus -34.07% for holding.
Reused 2021–2023 results stay exploratory. No promotion and no default-simulator change.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/hold_switch.json) ·
[Evaluation](evaluation.json) · [Methods](../../docs/hold-switch.md)

## Decision

Screen passed: `False`.
Candidate: `False`.
Window gates: `False`.
Rising-year gates: `False`.
Control reproduced: `True`.
Next seeds: `[]`.

The screen uses 2018–2020 stock and ETF means, median stock
excess, mean drawdown and every rising training year. Declining
stocks are an ex-post reporting cohort.

## 2018–2020

Each account starts with $100,000. Training executions run from January 2, 2018 through December 2, 2020.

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
| Hold-or-switch ridge | stocks | 60.88% | 58.15% | +2.73 pp | -38.86% | -36.40% | $3501 | +2.58 pp | 20.0 | 2 | 1 |
| Hold-or-switch ridge | etfs | 70.03% | 47.15% | +22.89 pp | -33.45% | -34.07% | $2223 | +3.57 pp | 14.0 | 0 | 0 |
| Hold-or-switch ridge | all | 62.29% | 56.45% | +5.83 pp | -38.03% | -36.05% | $3304 | +2.73 pp | 19.0 | 2 | 1 |

Year slices stay reporting for development and score rising training years.

| Year | Holding | Always long | Control | Candidate | Candidate excess | Rising |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2018 | -0.36% | -0.21% | 4.01% | 3.00% | +3.36 pp | `False` |
| 2019 | 33.45% | 33.77% | 20.62% | 24.74% | -8.71 pp | `True` |
| 2020 | 15.09% | 12.98% | 25.81% | 23.03% | +7.94 pp | `True` |

## 2021–2023

Each account starts with $100,000. Development uses the standard validation episodes: first fill on the session after January 4, 2021, last session November 30, 2023.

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
| Hold-or-switch ridge | stocks | 15.12% | 32.63% | -17.50 pp | -36.15% | -32.91% | $10280 | -8.81 pp | 121.2 | 3 | 1 |
| Hold-or-switch ridge | etfs | -3.19% | 19.47% | -22.66 pp | -31.54% | -27.71% | $10044 | -13.00 pp | 120.0 | 0 | 0 |
| Hold-or-switch ridge | all | 12.31% | 30.60% | -18.30 pp | -35.44% | -32.11% | $10244 | -9.45 pp | 121.0 | 3 | 1 |

Year slices stay reporting for development and score rising training years.

| Year | Holding | Always long | Control | Candidate | Candidate excess | Rising |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2021 | 31.44% | 30.42% | 9.54% | 14.11% | -17.33 pp | `True` |
| 2022 | -8.01% | -8.81% | -2.96% | -7.16% | +0.85 pp | `False` |
| 2023 | 11.35% | 11.31% | 0.87% | 7.79% | -3.56 pp | `True` |

Colab CPU session `rl-stocks-cpu-37e2898b88f0` fitted and evaluated seed 11.
Evaluation SHA256 `143d7c99b1f9169e56fa54e50f54663bca2d005403496417a757e6dfefe437d5`.

No orders.
