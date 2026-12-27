# EMA and stochastic momentum · December 27, 2026

**Close this comparison. No seed passed.** Adding six daily EMA/SMI
fields improved the mean net result by 4.24 percentage points over the
original one-session ridge predictor. The augmented model trailed holding
by 8.07 points and forecast error increased slightly. Keep the original
inputs for the next independent comparison.

![Monthly returns after costs and paired differences](returns.png)

## Matched accounts

Cumulative returns cover January 2, 2018 through December 2, 2020.
Each of 22 stocks and four ETFs started with $100,000. Results include
the same costs, protections and 20-session limit. Drawdown averages
individual account maximum drawdowns. Median excess compares each stock
with its own holding return, in percentage points.

| Model | Net | Stocks | ETFs | Drawdown | Median excess | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | −36.05% | 0.00 | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −40.48% | −11.29 | $2,774 | 4/22 |
| Ridge 11 | 43.86% | 45.75% | 33.50% | −36.11% | +0.57 | $2,420 | 11/22 |
| Ridge 23 | 42.97% | 43.69% | 39.04% | −35.06% | −8.12 | $2,256 | 10/22 |
| Ridge 37 | 45.59% | 46.30% | 41.68% | −36.76% | −3.08 | $2,488 | 10/22 |
| Ridge mean | 44.14% | 45.25% | 38.07% | −35.98% | −3.54 | $2,388 | — |
| EMA/SMI 11 | 41.30% | 43.83% | 27.39% | −36.00% | +0.57 | $2,430 | 11/22 |
| EMA/SMI 23 | 48.79% | 50.32% | 40.39% | −34.53% | −12.25 | $2,264 | 9/22 |
| EMA/SMI 37 | 55.05% | 57.48% | 41.70% | −34.50% | +2.03 | $2,505 | 13/22 |
| EMA/SMI mean | 48.38% | 50.54% | 36.49% | −35.01% | −3.22 | $2,400 | — |

The comparison improved returns on 14 of 26 accounts relative to ridge.
Averaging each stock over seeds before comparing against holding gives
9 of 22 wins for EMA/SMI and 10 for ridge. The average of the three
within-seed median excess returns was −3.22 points for EMA/SMI. Its
stock and ETF returns lagged holding by 7.61 and 10.65 points.

## Predictions and trading behavior

| Seed | Error reduction vs past mean | Error reduction vs ridge | Years beating both | Gain vs ridge (pp) | Gain excluding best paired date (pp) | Short requests | Short contribution (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | −0.089% | −0.044% | 0 | −2.56 | −3.39 | 145 | −0.32 |
| 23 | −0.065% | −0.038% | 0 | +5.81 | +4.99 | 34 | +0.17 |
| 37 | +0.028% | −0.014% | 1 | +9.46 | +7.52 | 34 | +0.15 |
| Mean | −0.042% | −0.032% | 1 | +4.24 | +3.38 | 71 | −0.001 |

The paired error test measures long-minus-short one-session squared error.
The mean reduction against ridge was +0.0005% in 2018, −0.0206% in 2019
and −0.0468% in 2020. Only 2018 beat both references. The best-day check
subtracts the largest contribution while keeping subsequent positions
unchanged. It is an attribution diagnostic.

The improvement in trading returns came mainly from reducing missed
overnight gains by 2.68 points and increasing intraday contributions by
1.60 points. Short contributions were nearly zero. Neither predictor
earned a positive return alongside positive short P&L on either declining
stock. These reporting groups never influenced fitting or selection.

## Provenance and cleanup

The [fixed protocol](../../configs/experiments/ema_smi.json) was committed
at `6ffbaa2` before the December 26 Colab CPU run. The [evaluation](evaluation.json)
was verified December 27. Training on Python 3.13.18 used identical
annual folds, date-block draws and label release cutoffs. The comparison
scored 18,876 of 19,136 decisions per seed and arm. The last ten
sessions retained trading decisions only. All 18 final models restored,
nine original export hashes matched and three reference trading paths
reproduced. Two offline evaluations agreed byte for byte. No checkpoints
were selected. The reused dates and survivor sample remain exploratory.
No development scoring, retired-test evaluation or promotion occurred.

Session `rl-stocks-cpu-f65d17c6e953` stopped and Colab reported zero
assignments and 199.75 units. Estimated consumption was 0.004503 units,
with 0.00 measured at display precision and 42.359314 cumulative units.
The [cleanup receipt](cleanup.json) covers 19,240,253 redundant upload
bytes. The archive, verified models, input payload and ledger remain local.
