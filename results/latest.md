# Latest research statistics

Last frozen replay and last completed training comparison on December 26, 2026.
**No model has passed multi-seed and prospective confirmation.**
No trading approval. Owned Colab shutdown verified.

## Robust panel regression · December 26, 2026

**Huber returned 43.28%, ridge 48.37% and holding 56.45%. No seed passed.**
The [full comparison](robust-panel-2026-12-26/README.md) covers January 2,
2018 through December 2, 2020 on 22 stocks and four ETFs. Each row is a
final fit across annual folds with no checkpoint selection. Returns are
cumulative. Drawdown averages individual maximum drawdowns.

| Arm and seed | Net | Stocks | ETFs | Drawdown | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | −36.05% | — |
| Always long | 43.28% | 43.85% | 40.14% | −40.48% | 4/22 |
| Ridge 11 | 50.44% | 50.52% | 49.97% | −40.45% | 6/22 |
| Ridge 23 | 51.38% | 51.45% | 51.04% | −40.45% | 9/22 |
| Ridge 37 | 43.28% | 43.85% | 40.14% | −40.48% | 4/22 |
| Huber 11 | 43.28% | 43.85% | 40.14% | −40.48% | 4/22 |
| Huber 23 | 43.28% | 43.85% | 40.14% | −40.48% | 4/22 |
| Huber 37 | 43.28% | 43.85% | 40.14% | −40.48% | 4/22 |

Huber requested long every day. Neither model shorted, so neither
achieved positive net returns with short gains on either declining stock.
Huber lowered pooled forecast error by 0.061% versus ridge. Excluding
windows touching April 6, 2020 left error 1.107% higher. The comparison
is closed without promotion, development scoring or retired-test access.

[Chart](robust-panel-2026-12-26/returns.png) · [Evaluation and dataset
identities](robust-panel-2026-12-26/evaluation.json) ·
[Protocol](../configs/experiments/robust_panel.json)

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

Colab CPU session `rl-stocks-cpu-79be48ba5ff2` used an estimated
0.004043 units, with 0.00 measured at display precision. The ledger
reached 42.354810 units. Colab confirmed 199.75 units and zero active
assignments. [Cleanup](robust-panel-2026-12-26/cleanup.json) removed
8,850,832 bytes of duplicate staging. All 18 models and the archive
were verified and retained.

Next, register the [separate EMA/SMI comparison](../docs/model-roadmap.md).
The matched input check covered 64,922 records. Keep sentiment disabled
pending source verification, the interrupted PPO/TRPO replay stopped
and the retired test closed.
