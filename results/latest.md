# Latest research statistics

Latest comparison verified December 27, 2026. Last training run December 26.
**No model has passed multi-seed and prospective confirmation.**
No trading approval. Owned Colab shutdown verified.

## Daily EMA/SMI · December 27, 2026

**EMA/SMI returned 48.38%, original ridge 44.14% and holding 56.45%.**
[No seed passed](ema-smi-2026-12-27/README.md). Stock performance improved
over ridge while ETF returns fell. The extra inputs increased directional
squared error by 0.032% versus ridge. Keep the seven daily inputs as the control.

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

Neither model had positive net and short gains together on either
declining stock. EMA/SMI short contributions averaged −0.001 points.
All fits were final with no checkpoint selection or promotion.

[Returns](ema-smi-2026-12-27/returns.png) · [Evaluation, input identities
and seed diagnostics](ema-smi-2026-12-27/evaluation.json) ·
[Protocol](../configs/experiments/ema_smi.json)

## Different stocks on the same dates · December 26, 2026

[Two frozen ridge models](stock-transfer-2026-12-26/README.md) reproduced
their original paths and traded all 85 stocks outside their fitting panel.
From January 2, 2018 through December 2, 2020, separated ridge earned
**36.43% versus 30.14% for holding**, with −42.43% mean drawdown.
Seeds 11, 23 and 37 earned 29.05%, 36.97% and 43.27%. One-session ridge
earned **29.14%** with −43.06% drawdown, from 23.91%, 33.00% and 30.51%.
Averaging each stock across seeds, the models beat holding on 51 and 43
of 85 respectively. Thirteen and three of 24 declining stocks had both
positive net returns and short gains. Both models lagged holding on the
original stocks. There were no unfamiliar ETFs.

[Chart](stock-transfer-2026-12-26/returns.png) · [All six cells, original
stocks, ETFs and transfer accounts](stock-transfer-2026-12-26/transfer.json)
· [Protocol](../configs/experiments/stock_transfer.json). No new training,
checkpoint selection, Colab charges or staging files. The dates were reused.
No promotion. Keep the retired test closed.

## Alpaca identifier check · December 27, 2026

The [local inventory](earnings-identity-2026-12-27/README.md) found no
permanent security identifier in the saved 26,545 daily bars for 22
stocks. Keep historical text disabled. No model or returns were scored.

## Earnings release pairs · December 26, 2026

[Four companies and eight releases](earnings-identity-2026-12-26/README.md)
had ticker and exchange evidence by the assumed decision dates after
checking an earlier Apple filing. The [initial review](earnings-identity-2026-12-26/pairs.json)
keeps the gap visible. See the [supplement](earnings-identity-2026-12-26/supplement.json).
Only one [guidance pair](earnings-identity-2026-12-26/guidance.json)
concerned the same fiscal period. The [price field audit](earnings-identity-2026-12-26/price-fields.json)
found ticker-only identifiers in all 22 retained stock histories.
Price-series identity and first publication remain unverified. We retained 28 additional unique SEC
sources, reproduced all checks offline and found no redundant downloads.
No sentiment fit, performance metrics, trades or Colab usage for this audit.

## Last completed RL development comparison · 2026-10-31

Seed 11, reused 2021–2023 development history. Each return is the mean net total
return after modeled costs across 22 stock and four ETF simulations, each run
separately. Drawdown is the mean of each simulation's maximum drawdown. Stock
excess is the median difference from holding in percentage points. The last
column counts declining stocks with both positive policy return and positive
short P&L, for reporting only.

| Model | Checkpoint | Steps | Overall | Stocks | ETFs | Stock excess | Drawdown | Profitable shorts on decliners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | Matched | — | 30.60% | 32.63% | 19.47% | 0.00 | −32.11% | — |
| SAC | Selected | 10,000 | 32.31% | 35.44% | 15.13% | +1.80 | −32.54% | 0/3 |
| SAC | Final | 100,000 | 30.01% | 32.70% | 15.25% | −2.70 | −33.87% | 1/3 |
| GRU-SAC | Selected | 10,000 | 31.28% | 34.28% | 14.81% | −2.30 | −32.60% | 0/3 |
| GRU-SAC | Final | 100,000 | 12.92% | 13.93% | 7.33% | −16.91 | −33.23% | 0/3 |
| Recurrent PPO | Selected | 40,000 | 21.81% | 23.08% | 14.81% | −8.99 | −34.59% | 1/3 |
| Recurrent PPO | Final | 100,000 | 18.48% | 21.77% | 0.43% | −5.24 | −35.10% | 0/3 |

The [GRU-SAC screen](recurrent-offpolicy-2026-10-31/README.md) failed and closed
before seeds 23 and 37. SAC's early lead over holding disappeared by 100,000
steps. Repeated selection on this period can exaggerate performance. One seed
cannot establish stability. The [saved comparison](recurrent-offpolicy-2026-10-31/acceptance.json)
contains the dataset and protocol hashes, all checkpoint curves and group metrics.

## Compute, cleanup and next action

Colab CPU session `rl-stocks-cpu-f65d17c6e953` used an estimated
0.004503 units, with 0.00 measured at display precision. The ledger
reached 42.359314 units. Colab confirmed 199.75 units and zero active
assignments. [Cleanup](ema-smi-2026-12-27/cleanup.json) removed 19,240,253
redundant upload bytes. All 18 models and the archive were retained.

Next, verify [SwingTrend](../docs/model-roadmap.md#3-swingtrend) on
growing prefixes before a separate comparison. Keep sentiment disabled,
the interrupted PPO/TRPO replay stopped and the retired test closed.
