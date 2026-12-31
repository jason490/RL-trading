# SPY-context screen · December 31, 2026

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%.
The SPY-context candidate returned 41.31%.
Candidate ETF mean drawdown was -34.14% versus -34.07% for holding, a 0.07-point gap.
Reused 2021–2023 results stay exploratory. No promotion and no default-simulator change.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/spy_context.json) ·
[Evaluation](evaluation.json) · [Methods](../../docs/spy-context.md)

## Decision

Screen passed: `False`.
Candidate: `False`.
Control reproduced: `True`.
Next seeds: `[]`.

The screen uses only 2018–2020 stock and ETF means, median stock
excess and mean drawdown. Declining stocks are an ex-post reporting
cohort.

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
| Seven-feature ridge | stocks | 65.40% | 58.15% | +7.26 pp | -38.23% | -36.40% | $7930 | +2.96 pp | 2 | 1 |
| Seven-feature ridge | etfs | 71.86% | 47.15% | +24.71 pp | -36.83% | -34.07% | $7878 | +7.54 pp | 0 | 0 |
| Seven-feature ridge | all | 66.39% | 56.45% | +9.94 pp | -38.02% | -36.05% | $7922 | +3.67 pp | 2 | 1 |
| SPY-context ridge | stocks | 43.21% | 58.15% | -14.94 pp | -41.17% | -36.40% | $10575 | -5.91 pp | 2 | 1 |
| SPY-context ridge | etfs | 30.88% | 47.15% | -16.27 pp | -34.14% | -34.07% | $10794 | -10.88 pp | 0 | 0 |
| SPY-context ridge | all | 41.31% | 56.45% | -15.14 pp | -40.09% | -36.05% | $10609 | -6.68 pp | 2 | 1 |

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
| Seven-feature ridge | stocks | 7.12% | 32.63% | -25.50 pp | -35.13% | -32.91% | $17538 | -13.43 pp | 3 | 1 |
| Seven-feature ridge | etfs | -6.25% | 19.47% | -25.72 pp | -28.48% | -27.71% | $19555 | -13.99 pp | 0 | 0 |
| Seven-feature ridge | all | 5.06% | 30.60% | -25.54 pp | -34.10% | -32.11% | $17848 | -13.52 pp | 3 | 1 |
| SPY-context ridge | stocks | 8.95% | 32.63% | -23.68 pp | -36.28% | -32.91% | $18401 | -12.81 pp | 3 | 1 |
| SPY-context ridge | etfs | -7.15% | 19.47% | -26.61 pp | -29.90% | -27.71% | $21298 | -13.63 pp | 0 | 0 |
| SPY-context ridge | all | 6.47% | 30.60% | -24.13 pp | -35.30% | -32.11% | $18846 | -12.94 pp | 3 | 1 |

Colab CPU session `rl-stocks-cpu-dc84e0ed67fb` fitted and evaluated seed 11.
Evaluation SHA256 `138c6552634e58570bf1d89e35b12d4d3797051c09aaa653d426467bb09d2b1f`.

No orders.
