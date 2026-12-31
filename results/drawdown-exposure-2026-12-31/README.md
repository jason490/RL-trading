# Drawdown-exposure screen · December 31, 2026

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%.
The learned-exposure candidate returned 25.29%.
Candidate ETF mean drawdown was -19.11% versus -34.07% for holding.
The fixed overlay diagnostic returned 34.17% and cannot pass the screen.
Reused 2021–2023 results stay exploratory. No promotion and no default-simulator change.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/drawdown_exposure.json) ·
[Evaluation](evaluation.json) · [Methods](../../docs/drawdown-exposure.md)

## Decision

Screen passed: `False`.
Candidate: `False`.
Control reproduced: `True`.
Next seeds: `[]`.

The screen uses only 2018–2020 stock and ETF means, median stock
excess and mean drawdown. Declining stocks are an ex-post reporting
cohort. The diagnostic overlay is a fixed rule and is not a learned model.

## 2018–2020

Each account starts with $100,000. Training executions run from January 2, 2018 through December 2, 2020.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Exposure | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 58.15% | 58.15% | +0.00 pp | -36.40% | -36.40% | $30 | — | — | 2 | 0 |
| Holding | etfs | 47.15% | 47.15% | +0.00 pp | -34.07% | -34.07% | $30 | — | — | 0 | 0 |
| Holding | all | 56.45% | 56.45% | +0.00 pp | -36.05% | -36.05% | $30 | — | — | 2 | 0 |
| Always long | stocks | 54.32% | 58.15% | -3.83 pp | -39.48% | -36.40% | $526 | +0.00 pp | — | 2 | 0 |
| Always long | etfs | 53.32% | 47.15% | +6.18 pp | -33.93% | -34.07% | $658 | +0.00 pp | — | 0 | 0 |
| Always long | all | 54.16% | 56.45% | -2.29 pp | -38.62% | -36.05% | $546 | +0.00 pp | — | 2 | 0 |
| Seven-feature ridge | stocks | 65.40% | 58.15% | +7.26 pp | -38.23% | -36.40% | $7930 | +2.96 pp | 1.00 | 2 | 1 |
| Seven-feature ridge | etfs | 71.86% | 47.15% | +24.71 pp | -36.83% | -34.07% | $7878 | +7.54 pp | 1.00 | 0 | 0 |
| Seven-feature ridge | all | 66.39% | 56.45% | +9.94 pp | -38.02% | -36.05% | $7922 | +3.67 pp | 1.00 | 2 | 1 |
| Learned exposure | stocks | 22.10% | 58.15% | -36.05 pp | -19.51% | -36.40% | $4580 | -1.99 pp | 0.62 | 2 | 0 |
| Learned exposure | etfs | 42.80% | 47.15% | -4.34 pp | -19.11% | -34.07% | $5440 | +7.44 pp | 0.78 | 0 | 0 |
| Learned exposure | all | 25.29% | 56.45% | -31.17 pp | -19.45% | -36.05% | $4713 | -0.54 pp | 0.64 | 2 | 0 |
| Fixed overlay | stocks | 33.40% | 58.15% | -24.75 pp | -23.25% | -36.40% | $4381 | +0.67 pp | 0.59 | 2 | 0 |
| Fixed overlay | etfs | 38.43% | 47.15% | -8.72 pp | -21.50% | -34.07% | $4679 | +4.45 pp | 0.69 | 0 | 0 |
| Fixed overlay | all | 34.17% | 56.45% | -22.28 pp | -22.98% | -36.05% | $4427 | +1.25 pp | 0.61 | 2 | 0 |

## 2021–2023

Each account starts with $100,000. Development uses the standard validation episodes: first fill on the session after January 4, 2021, last session November 30, 2023.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Exposure | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 32.63% | 32.63% | +0.00 pp | -32.91% | -32.91% | $30 | — | — | 3 | 0 |
| Holding | etfs | 19.47% | 19.47% | +0.00 pp | -27.71% | -27.71% | $30 | — | — | 0 | 0 |
| Holding | all | 30.60% | 30.60% | +0.00 pp | -32.11% | -32.11% | $30 | — | — | 3 | 0 |
| Always long | stocks | 30.83% | 32.63% | -1.80 pp | -34.24% | -32.91% | $401 | +0.00 pp | — | 3 | 0 |
| Always long | etfs | 12.69% | 19.47% | -6.78 pp | -31.25% | -27.71% | $413 | +0.00 pp | — | 0 | 0 |
| Always long | all | 28.04% | 30.60% | -2.56 pp | -33.78% | -32.11% | $403 | +0.00 pp | — | 3 | 0 |
| Seven-feature ridge | stocks | 7.12% | 32.63% | -25.50 pp | -35.13% | -32.91% | $17538 | -13.43 pp | 1.00 | 3 | 1 |
| Seven-feature ridge | etfs | -6.25% | 19.47% | -25.72 pp | -28.48% | -27.71% | $19555 | -13.99 pp | 1.00 | 0 | 0 |
| Seven-feature ridge | all | 5.06% | 30.60% | -25.54 pp | -34.10% | -32.11% | $17848 | -13.52 pp | 1.00 | 3 | 1 |
| Learned exposure | stocks | 1.22% | 32.63% | -31.41 pp | -21.60% | -32.91% | $10335 | -6.91 pp | 0.58 | 3 | 0 |
| Learned exposure | etfs | -11.35% | 19.47% | -30.81 pp | -23.43% | -27.71% | $14422 | -13.31 pp | 0.76 | 0 | 0 |
| Learned exposure | all | -0.72% | 30.60% | -31.32 pp | -21.88% | -32.11% | $10964 | -7.89 pp | 0.61 | 3 | 0 |
| Fixed overlay | stocks | 2.67% | 32.63% | -29.96 pp | -21.30% | -32.91% | $9550 | -6.51 pp | 0.56 | 3 | 1 |
| Fixed overlay | etfs | -7.65% | 19.47% | -27.11 pp | -21.08% | -27.71% | $12986 | -12.33 pp | 0.67 | 0 | 0 |
| Fixed overlay | all | 1.08% | 30.60% | -29.52 pp | -21.27% | -32.11% | $10079 | -7.41 pp | 0.58 | 3 | 1 |

Colab CPU session `rl-stocks-cpu-b33938ebe86b` fitted and evaluated seed 11.
Evaluation SHA256 `856d54b407e4d8e1824d8f02d7423a2abfad320140faf9061b6f312eb2a279d5`.

No orders.
