# Confirmed swing measurements · December 27, 2026

**Close this comparison. No seed passed.** SwingTrend improved mean net
return over ridge by 2.95 percentage points. Every seed improved, even
after removing its strongest paired trading date. The model still lagged
holding by 9.35 points. It failed the forecast, stock, ETF and median
excess requirements.

![Cumulative returns and seed range of the paired differences](returns.png)

## Account performance

Net returns cover January 2, 2018 through December 2, 2020 with $100,000
per instrument. The 22 stocks and four ETFs have equal initial weights.
Drawdown averages their individual maximum drawdowns. The median is stock
excess return against holding in percentage points. Each fit is final.

| Model | Net | Stocks | ETFs | Drawdown | Median excess | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | −36.05% | 0.00 | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −40.48% | −11.29 | $2,774 | 4/22 |
| Ridge 11 | 43.86% | 45.75% | 33.50% | −36.11% | +0.57 | $2,420 | 11/22 |
| Ridge 23 | 42.97% | 43.69% | 39.04% | −35.06% | −8.12 | $2,256 | 10/22 |
| Ridge 37 | 45.59% | 46.30% | 41.68% | −36.76% | −3.08 | $2,488 | 10/22 |
| Ridge mean | 44.14% | 45.25% | 38.07% | −35.98% | −3.54 | $2,388 | — |
| SwingTrend 11 | 45.12% | 49.57% | 20.68% | −36.50% | +2.43 | $2,487 | 11/22 |
| SwingTrend 23 | 47.84% | 49.45% | 39.04% | −35.45% | −11.23 | $2,359 | 8/22 |
| SwingTrend 37 | 48.32% | 49.53% | 41.68% | −36.40% | −6.56 | $2,554 | 9/22 |
| SwingTrend mean | 47.10% | 49.51% | 33.80% | −36.12% | −5.12 | $2,467 | — |

SwingTrend improved 12 of 26 accounts over ridge. After averaging each
stock across seeds, both models beat holding on 10 of 22 stocks.
SwingTrend's stock and ETF returns lagged holding by 8.63 and 13.35
points respectively. The loss of ETF performance came mostly from seed
11. The largest contribution to the overall gain was a 2.84-point
reduction in missed overnight returns.

## Forecast and short-side results

| Seed | Error reduction vs past mean | Error reduction vs ridge | Net gain vs ridge (pp) | Gain excluding best date (pp) | Short requests | Short contribution (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | −0.051% | −0.006% | +1.26 | +0.21 | 80 | +0.64 |
| 23 | −0.036% | −0.008% | +4.87 | +4.25 | 37 | +0.27 |
| 37 | +0.058% | +0.016% | +2.73 | +2.06 | 34 | +0.17 |
| Mean | −0.0095% | +0.00036% | +2.95 | +2.45 | 50.3 | +0.36 |

No year beat both predictive references in any seed. Directional squared
error relative to ridge increased by 0.0116% in 2018 and 0.0175% in
2019. In 2020 it decreased by 0.0089% but exceeded the historical mean
forecast's error by 0.0770%. Short P&L was positive across the panel for
each seed. Neither model achieved both positive net and short returns
on either of the two declining stocks. This group was reporting-only.

## Verification and retention

The [protocol](../../configs/experiments/swingtrend.json) was frozen at
`8eb6e9d`. The [evaluation](evaluation.json) includes dataset identities,
monthly curves, annual error totals, accepted requests, costs and gates.
The [input verification](../../docs/strategy-inputs.md#confirmed-swingtrend-measurements)
covered every synthetic prefix and three historical prefixes per symbol.
Thirteen fields joined the seven original inputs. No EMA/SMI fields or
strategy orders were used. The simulator and annual label cutoffs were
unchanged. Of 19,136 requests per arm and seed, 18,876 had released
evaluation targets. There was no checkpoint selection, development
evaluation, retired-test access or promotion.

Colab CPU session `rl-stocks-cpu-827b3225efa0` ran Python 3.13.18.
All 18 models restored. All nine ridge exports and three original
trading paths matched. Two replays produced identical reports.
Estimated consumption was 0.004573 units and the measured debit was
0.00 at display precision. The ledger reached 42.363887 units.
Colab confirmed shutdown, 199.75 units and zero active sessions.
[Cleanup](cleanup.json) removed 18,328,032 bytes of verified duplicate
staging. The archive, models, input payload and ledger were retained.
