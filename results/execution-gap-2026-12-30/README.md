# Always-long execution gap · December 30, 2026

**On 2018–2020, always-long under the current simulator returned 43.28%.**
Matched holding returned 56.45%. The declared next study is
`versioned-simulation-contract`. Reused 2021–2023 results stay exploratory.
This measurement does not promote a rule, change gates or mutate the
frozen default simulator.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/execution_gap.json) ·
[Replay](replay.json) · [Methods](../../docs/execution-gap.md)

## Decision

Always-long matches holding: `False`.
2018–2020 all-panel deficit versus holding: 13.18 points.
Recovered share of that deficit:

- No 20-session exit: 0.83
- No target-zone exits: -0.09
- Neither constraint: 0.95

The decision uses only 2018–2020 stock and ETF means. Declining stocks
are an ex-post reporting cohort.

## 2018–2020

Each account starts with $100,000. Training executions run from January 2, 2018 through December 2, 2020.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Flat sessions | Holding-limit exits | Target exits | Stops | Costs | Short | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 58.15% | 58.15% | +0.00 pp | -36.40% | -36.40% | 0.0 | 0.00 | 0.00 | 0.00 | $30 | — | 2 | 0 |
| Holding | etfs | 47.15% | 47.15% | +0.00 pp | -34.07% | -34.07% | 0.0 | 0.00 | 0.00 | 0.00 | $30 | — | 0 | 0 |
| Holding | all | 56.45% | 56.45% | +0.00 pp | -36.05% | -36.05% | 0.0 | 0.00 | 0.00 | 0.00 | $30 | — | 2 | 0 |
| Always long, current simulator | stocks | 43.85% | 58.15% | -14.30 pp | -40.93% | -36.40% | 39.2 | 33.09 | 1.27 | 5.95 | $2766 | +0.00 pp | 2 | 0 |
| Always long, current simulator | etfs | 40.14% | 47.15% | -7.00 pp | -38.03% | -34.07% | 40.5 | 31.50 | 1.75 | 8.25 | $2820 | +0.00 pp | 0 | 0 |
| Always long, current simulator | all | 43.28% | 56.45% | -13.18 pp | -40.48% | -36.05% | 39.4 | 32.85 | 1.35 | 6.31 | $2774 | +0.00 pp | 2 | 0 |
| Always long, no 20-session exit | stocks | 54.32% | 58.15% | -3.83 pp | -39.48% | -36.40% | 5.1 | 0.00 | 4.64 | 3.32 | $526 | +0.00 pp | 2 | 0 |
| Always long, no 20-session exit | etfs | 53.32% | 47.15% | +6.18 pp | -33.93% | -34.07% | 7.0 | 0.00 | 6.50 | 4.50 | $658 | +0.00 pp | 0 | 0 |
| Always long, no 20-session exit | all | 54.16% | 56.45% | -2.29 pp | -38.62% | -36.05% | 5.4 | 0.00 | 4.92 | 3.50 | $546 | +0.00 pp | 2 | 0 |
| Always long, no target-zone exits | stocks | 42.74% | 58.15% | -15.40 pp | -40.91% | -36.40% | 39.2 | 33.23 | 0.00 | 6.00 | $2711 | +0.00 pp | 2 | 0 |
| Always long, no target-zone exits | etfs | 38.59% | 47.15% | -8.55 pp | -38.05% | -34.07% | 40.5 | 32.25 | 0.00 | 8.25 | $2755 | +0.00 pp | 0 | 0 |
| Always long, no target-zone exits | all | 42.10% | 56.45% | -14.35 pp | -40.47% | -36.05% | 39.4 | 33.08 | 0.00 | 6.35 | $2718 | +0.00 pp | 2 | 0 |
| Always long, neither constraint | stocks | 57.64% | 58.15% | -0.51 pp | -38.37% | -36.40% | 2.0 | 0.00 | 0.00 | 2.00 | $135 | +0.00 pp | 2 | 0 |
| Always long, neither constraint | etfs | 45.60% | 47.15% | -1.54 pp | -35.40% | -34.07% | 2.5 | 0.00 | 0.00 | 2.50 | $166 | +0.00 pp | 0 | 0 |
| Always long, neither constraint | all | 55.79% | 56.45% | -0.67 pp | -37.92% | -36.05% | 2.1 | 0.00 | 0.00 | 2.08 | $140 | +0.00 pp | 2 | 0 |

## 2021–2023

Each account starts with $100,000. Development uses the standard validation episodes: first fill on the session after January 4, 2021, last session November 30, 2023.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Flat sessions | Holding-limit exits | Target exits | Stops | Costs | Short | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 32.63% | 32.63% | +0.00 pp | -32.91% | -32.91% | 0.0 | 0.00 | 0.00 | 0.00 | $30 | — | 3 | 0 |
| Holding | etfs | 19.47% | 19.47% | +0.00 pp | -27.71% | -27.71% | 0.0 | 0.00 | 0.00 | 0.00 | $30 | — | 0 | 0 |
| Holding | all | 30.60% | 30.60% | +0.00 pp | -32.11% | -32.11% | 0.0 | 0.00 | 0.00 | 0.00 | $30 | — | 3 | 0 |
| Always long, current simulator | stocks | 28.97% | 32.63% | -3.65 pp | -34.84% | -32.91% | 37.9 | 33.77 | 0.77 | 4.05 | $2786 | +0.00 pp | 3 | 0 |
| Always long, current simulator | etfs | 12.06% | 19.47% | -7.40 pp | -29.53% | -27.71% | 38.5 | 31.75 | 0.25 | 6.75 | $2498 | +0.00 pp | 0 | 0 |
| Always long, current simulator | all | 26.37% | 30.60% | -4.23 pp | -34.02% | -32.11% | 38.0 | 33.46 | 0.69 | 4.46 | $2742 | +0.00 pp | 3 | 0 |
| Always long, no 20-session exit | stocks | 30.83% | 32.63% | -1.80 pp | -34.24% | -32.91% | 3.9 | 0.00 | 3.59 | 2.32 | $401 | +0.00 pp | 3 | 0 |
| Always long, no 20-session exit | etfs | 12.69% | 19.47% | -6.78 pp | -31.25% | -27.71% | 4.8 | 0.00 | 3.75 | 3.00 | $413 | +0.00 pp | 0 | 0 |
| Always long, no 20-session exit | all | 28.04% | 30.60% | -2.56 pp | -33.78% | -32.11% | 4.0 | 0.00 | 3.62 | 2.42 | $403 | +0.00 pp | 3 | 0 |
| Always long, no target-zone exits | stocks | 28.47% | 32.63% | -4.15 pp | -34.90% | -32.91% | 37.8 | 33.86 | 0.00 | 3.91 | $2752 | +0.00 pp | 3 | 0 |
| Always long, no target-zone exits | etfs | 12.13% | 19.47% | -7.34 pp | -29.53% | -27.71% | 38.5 | 31.75 | 0.00 | 6.75 | $2489 | +0.00 pp | 0 | 0 |
| Always long, no target-zone exits | all | 25.96% | 30.60% | -4.64 pp | -34.07% | -32.11% | 37.9 | 33.54 | 0.00 | 4.35 | $2711 | +0.00 pp | 3 | 0 |
| Always long, neither constraint | stocks | 32.76% | 32.63% | +0.13 pp | -33.98% | -32.91% | 0.8 | 0.00 | 0.00 | 0.82 | $73 | +0.00 pp | 3 | 0 |
| Always long, neither constraint | etfs | 18.62% | 19.47% | -0.84 pp | -28.69% | -27.71% | 0.5 | 0.00 | 0.00 | 0.50 | $59 | +0.00 pp | 0 | 0 |
| Always long, neither constraint | all | 30.58% | 30.60% | -0.02 pp | -33.17% | -32.11% | 0.8 | 0.00 | 0.00 | 0.77 | $71 | +0.00 pp | 3 | 0 |

Colab CPU session `rl-stocks-cpu-415df26516fa` replayed the fixed paths.
Replay SHA256 `fb683c143a6b7b329b2098719c0ccea82d01d02ecfeecf9112144e2c19cfc873`.

No orders.
