# Frozen latest-year observation · December 31, 2026

**This diagnostic cannot pass a screen or select a model.** Holding returned 12.21% on completed 2026 sessions through December 30.
The frozen seven-feature ridge returned 1.86%.
The frozen hold-or-switch candidate returned 7.99%.
December 30 is included because Yahoo later published a finite close.
December 31 is not yet a completed session.
No fitting, selection, promotion or orders.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/latest_year_observation.json) ·
[Evaluation](evaluation.json) · [Methods](../../docs/latest-year-observation.md)

## Decision

Used for selection: `False`.
Can pass a screen: `False`.
Training performed: `False`.

The observation uses already fitted development weights. Reused 2024+
bars remain unused for checkpoint selection. Declining stocks are an
ex-post reporting cohort. The hold-or-switch hypothesis stays unused
for promotion after its seed-11 screen.

## 2026

Each account starts with $100,000. The first decision is January 2, 2026.
The last completed session is December 30, 2026. Warmup bars from 2024–2025
supply causal features only.

| Arm | Group | Net | Holding | Excess | Drawdown | Hold DD | Costs | Short | Exposure | Switches | Decliners | Positive with short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | stocks | 13.22% | 13.22% | +0.00 pp | -20.99% | -20.99% | $30 | — | — | — | 6 | 0 |
| Holding | etfs | 6.66% | 6.66% | +0.00 pp | -14.59% | -14.59% | $30 | — | — | — | 0 | 0 |
| Holding | all | 12.21% | 12.21% | +0.00 pp | -20.00% | -20.00% | $30 | — | — | — | 6 | 0 |
| Always long | stocks | 12.84% | 13.22% | -0.38 pp | -21.72% | -20.99% | $236 | +0.00 pp | — | — | 6 | 0 |
| Always long | etfs | 5.94% | 6.66% | -0.72 pp | -14.55% | -14.59% | $250 | +0.00 pp | — | — | 0 | 0 |
| Always long | all | 11.78% | 12.21% | -0.43 pp | -20.61% | -20.00% | $239 | +0.00 pp | — | — | 6 | 0 |
| Seven-feature ridge | stocks | 1.90% | 13.22% | -11.32 pp | -23.30% | -20.99% | $5763 | -6.49 pp | 1.00 | — | 6 | 2 |
| Seven-feature ridge | etfs | 1.64% | 6.66% | -5.02 pp | -16.78% | -14.59% | $7938 | -2.24 pp | 1.00 | — | 0 | 0 |
| Seven-feature ridge | all | 1.86% | 12.21% | -10.35 pp | -22.30% | -20.00% | $6097 | -5.83 pp | 1.00 | — | 6 | 2 |
| Learned exposure | stocks | 2.00% | 13.22% | -11.22 pp | -12.67% | -20.99% | $3297 | -3.56 pp | 0.54 | — | 6 | 3 |
| Learned exposure | etfs | 1.81% | 6.66% | -4.85 pp | -12.69% | -14.59% | $6791 | -0.73 pp | 0.85 | — | 0 | 0 |
| Learned exposure | all | 1.97% | 12.21% | -10.24 pp | -12.68% | -20.00% | $3835 | -3.12 pp | 0.59 | — | 6 | 3 |
| SPY-context ridge | stocks | 2.91% | 13.22% | -10.30 pp | -23.97% | -20.99% | $5576 | -5.87 pp | 1.00 | — | 6 | 2 |
| SPY-context ridge | etfs | 0.45% | 6.66% | -6.21 pp | -19.90% | -14.59% | $7985 | -2.17 pp | 1.00 | — | 0 | 0 |
| SPY-context ridge | all | 2.54% | 12.21% | -9.67 pp | -23.35% | -20.00% | $5947 | -5.31 pp | 1.00 | — | 6 | 2 |
| Hold-or-switch ridge | stocks | 9.23% | 13.22% | -3.99 pp | -23.15% | -20.99% | $3526 | -2.56 pp | 1.00 | 43.8 | 6 | 2 |
| Hold-or-switch ridge | etfs | 1.17% | 6.66% | -5.49 pp | -15.16% | -14.59% | $3778 | -1.83 pp | 1.00 | 43.0 | 0 | 0 |
| Hold-or-switch ridge | all | 7.99% | 12.21% | -4.22 pp | -21.92% | -20.00% | $3565 | -2.45 pp | 1.00 | 43.7 | 6 | 2 |

Evaluation SHA256 `58a9a1d8d54b172db2c1a3ff73b39373d5709b63e55aa8b550601aaf25879338`.

No orders.
