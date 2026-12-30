# Open-hold supervised and PPO comparison · December 30, 2026

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The supervised ridge returned 66.39% and beat holding on
mean net return, but ETF mean drawdown was 2.75 points worse than holding.
PPO selected and final weights both returned 37.14%.
The hypothesis is closed without seeds 23 or 37. Reused 2021–2023
results stay exploratory. No promotion and no default-simulator change.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/open_hold_compare.json) ·
[Evaluation](evaluation.json) · [Methods](../../docs/open-hold-compare.md)

## Decision

Screen passed: `False`.
Supervised: `False`.
PPO selected: `False`.
PPO final: `False`.
Selected checkpoint: 49152 transitions.
Checkpoint 2018–2020 mean net returns: 16384=16.11%, 32768=18.63%, 49152=37.14%.

The screen uses only 2018–2020 stock and ETF means, median stock
excess and mean drawdown. Declining stocks are an ex-post reporting
cohort. Always-long under the open-hold contract reproduced the
execution-gap path without the 20-session exit.

## 2018–2020

Each account starts with $100,000. Training executions run from January 2, 2018 through December 2, 2020.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 58.15% | 58.15% | +0.00 pp | -36.40% | -36.40% | $30 | — | 2 | 0 |
| Holding | etfs | 47.15% | 47.15% | +0.00 pp | -34.07% | -34.07% | $30 | — | 0 | 0 |
| Holding | all | 56.45% | 56.45% | +0.00 pp | -36.05% | -36.05% | $30 | — | 2 | 0 |
| Always long | stocks | 54.32% | 58.15% | -3.83 pp | -39.48% | -36.40% | $526 | +0.00 pp | 2 | 0 |
| Always long | etfs | 53.32% | 47.15% | +6.18 pp | -33.93% | -34.07% | $658 | +0.00 pp | 0 | 0 |
| Always long | all | 54.16% | 56.45% | -2.29 pp | -38.62% | -36.05% | $546 | +0.00 pp | 2 | 0 |
| Supervised ridge | stocks | 65.40% | 58.15% | +7.26 pp | -38.23% | -36.40% | $7930 | +2.96 pp | 2 | 1 |
| Supervised ridge | etfs | 71.86% | 47.15% | +24.71 pp | -36.83% | -34.07% | $7878 | +7.54 pp | 0 | 0 |
| Supervised ridge | all | 66.39% | 56.45% | +9.94 pp | -38.02% | -36.05% | $7922 | +3.67 pp | 2 | 1 |
| PPO selected | stocks | 36.73% | 58.15% | -21.42 pp | -25.39% | -36.40% | $5642 | -0.81 pp | 2 | 0 |
| PPO selected | etfs | 39.43% | 47.15% | -7.72 pp | -18.63% | -34.07% | $4472 | +1.27 pp | 0 | 0 |
| PPO selected | all | 37.14% | 56.45% | -19.31 pp | -24.35% | -36.05% | $5462 | -0.49 pp | 2 | 0 |
| PPO final | stocks | 36.73% | 58.15% | -21.42 pp | -25.39% | -36.40% | $5642 | -0.81 pp | 2 | 0 |
| PPO final | etfs | 39.43% | 47.15% | -7.72 pp | -18.63% | -34.07% | $4472 | +1.27 pp | 0 | 0 |
| PPO final | all | 37.14% | 56.45% | -19.31 pp | -24.35% | -36.05% | $5462 | -0.49 pp | 2 | 0 |

## 2021–2023

Each account starts with $100,000. Development uses the standard validation episodes: first fill on the session after January 4, 2021, last session November 30, 2023.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 32.63% | 32.63% | +0.00 pp | -32.91% | -32.91% | $30 | — | 3 | 0 |
| Holding | etfs | 19.47% | 19.47% | +0.00 pp | -27.71% | -27.71% | $30 | — | 0 | 0 |
| Holding | all | 30.60% | 30.60% | +0.00 pp | -32.11% | -32.11% | $30 | — | 3 | 0 |
| Always long | stocks | 30.83% | 32.63% | -1.80 pp | -34.24% | -32.91% | $401 | +0.00 pp | 3 | 0 |
| Always long | etfs | 12.69% | 19.47% | -6.78 pp | -31.25% | -27.71% | $413 | +0.00 pp | 0 | 0 |
| Always long | all | 28.04% | 30.60% | -2.56 pp | -33.78% | -32.11% | $403 | +0.00 pp | 3 | 0 |
| Supervised ridge | stocks | 7.12% | 32.63% | -25.50 pp | -35.13% | -32.91% | $17538 | -13.43 pp | 3 | 1 |
| Supervised ridge | etfs | -6.25% | 19.47% | -25.72 pp | -28.48% | -27.71% | $19555 | -13.99 pp | 0 | 0 |
| Supervised ridge | all | 5.06% | 30.60% | -25.54 pp | -34.10% | -32.11% | $17848 | -13.52 pp | 3 | 1 |
| PPO selected | stocks | 10.04% | 32.63% | -22.59 pp | -22.37% | -32.91% | $4711 | -1.06 pp | 3 | 1 |
| PPO selected | etfs | 1.61% | 19.47% | -17.86 pp | -20.60% | -27.71% | $2365 | -3.92 pp | 0 | 0 |
| PPO selected | all | 8.74% | 30.60% | -21.86 pp | -22.10% | -32.11% | $4350 | -1.50 pp | 3 | 1 |
| PPO final | stocks | 10.04% | 32.63% | -22.59 pp | -22.37% | -32.91% | $4711 | -1.06 pp | 3 | 1 |
| PPO final | etfs | 1.61% | 19.47% | -17.86 pp | -20.60% | -27.71% | $2365 | -3.92 pp | 0 | 0 |
| PPO final | all | 8.74% | 30.60% | -21.86 pp | -22.10% | -32.11% | $4350 | -1.50 pp | 3 | 1 |

Colab CPU session `rl-stocks-cpu-a351f82bbfe0` trained and evaluated seed 11.
Evaluation SHA256 `33041ebe591993607338a004410f09328a54396beb87b27846b9bdee8c320b8c`.

No orders.
