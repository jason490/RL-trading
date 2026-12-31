# Frozen 2026 observation · December 31, 2026

**This diagnostic cannot pass a screen or select a model.** Holding returned 13.35% on completed 2026 sessions through December 29.
The frozen seven-feature ridge returned 2.83%.
December 30 is excluded because Yahoo had not published a finite close.
No fitting, selection, promotion or orders.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/current_year_observation.json) ·
[Evaluation](evaluation.json) · [Methods](../../docs/current-year-observation.md)

## Decision

Used for selection: `False`.
Can pass a screen: `False`.
Training performed: `False`.

The observation uses already fitted development weights. Reused 2024+
bars remain unused for checkpoint selection. Declining stocks are an
ex-post reporting cohort.

## 2026

Each account starts with $100,000. The first decision is January 2, 2026.
The last completed session is December 29, 2026. Warmup bars from 2024–2025
supply causal features only.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Exposure | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 14.36% | 14.36% | +0.00 pp | -20.99% | -20.99% | $30 | — | — | 6 | 0 |
| Holding | etfs | 7.77% | 7.77% | +0.00 pp | -14.59% | -14.59% | $30 | — | — | 0 | 0 |
| Holding | all | 13.35% | 13.35% | +0.00 pp | -20.00% | -20.00% | $30 | — | — | 6 | 0 |
| Always long | stocks | 14.01% | 14.36% | -0.35 pp | -21.72% | -20.99% | $236 | +0.00 pp | — | 6 | 0 |
| Always long | etfs | 7.06% | 7.77% | -0.71 pp | -14.55% | -14.59% | $250 | +0.00 pp | — | 0 | 0 |
| Always long | all | 12.94% | 13.35% | -0.41 pp | -20.61% | -20.00% | $239 | +0.00 pp | — | 6 | 0 |
| Seven-feature ridge | stocks | 2.85% | 14.36% | -11.52 pp | -23.27% | -20.99% | $5762 | -6.54 pp | 1.00 | 6 | 2 |
| Seven-feature ridge | etfs | 2.72% | 7.77% | -5.06 pp | -16.76% | -14.59% | $7938 | -2.24 pp | 1.00 | 0 | 0 |
| Seven-feature ridge | all | 2.83% | 13.35% | -10.52 pp | -22.26% | -20.00% | $6097 | -5.88 pp | 1.00 | 6 | 2 |
| Learned exposure | stocks | 2.59% | 14.36% | -11.77 pp | -12.64% | -20.99% | $3296 | -3.60 pp | 0.54 | 6 | 3 |
| Learned exposure | etfs | 2.71% | 7.77% | -5.06 pp | -12.63% | -14.59% | $6790 | -0.73 pp | 0.85 | 0 | 0 |
| Learned exposure | all | 2.61% | 13.35% | -10.74 pp | -12.64% | -20.00% | $3833 | -3.16 pp | 0.59 | 6 | 3 |
| SPY-context ridge | stocks | 3.83% | 14.36% | -10.53 pp | -23.97% | -20.99% | $5573 | -5.95 pp | 1.00 | 6 | 2 |
| SPY-context ridge | etfs | 1.53% | 7.77% | -6.24 pp | -19.71% | -14.59% | $7985 | -2.17 pp | 1.00 | 0 | 0 |
| SPY-context ridge | all | 3.48% | 13.35% | -9.87 pp | -23.31% | -20.00% | $5944 | -5.37 pp | 1.00 | 6 | 2 |

Evaluation SHA256 `5ef719e56940f08bf304076d086b2e9c0408878bba4813429e5983e3170bdb26`.

No orders.
