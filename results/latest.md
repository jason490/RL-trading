# Latest research statistics

**No model has passed multi-seed and prospective confirmation.** No orders.
Last training and sector replay on December 29, 2026. Reverified December 30.
Start with the [current plan](../docs/model-roadmap.md#current-plan--december-29).
The [dated index](README.md) retains earlier outcomes and failed hypotheses.

## Frozen observation · December 30

[Registered all nine original PPO and SAC checkpoints](forward-shadow-2026-12-30/README.md)
at 01:37 UTC from clean source `8e2f96d`. The 234 input and action checks
passed. Yahoo lacked the December 29 close for all 37 symbols in the warmup
request. Zero decisions, zero settled sessions, no returns yet. The first
eligible collection is December 30 at 21:15 UTC. No backfill or orders.

## Where the lead came from · December 29

**Separated ridge with long or short requests had the highest mean return**
of five matched models. On the 85 additional stocks it beat holding on 61
by seed average and 40 in every seed. Its 14.80-point lead remained 13.64
without Deere or 12.13 without financials. Removing June 2020's contribution
left just 2.65 points. On the original 22 stocks the lead fell from +13.10 to
−1.51 points. No new fit or change to the failed drawdown decision.

| Model | Original stock mean | ETF mean | 85 additional stocks | Additional stocks' short contribution |
| --- | ---: | ---: | ---: | ---: |
| Holding | 58.15% | 47.15% | 30.14% | — |
| One session | 45.25% | 38.07% | 29.14% | +1.08 pp |
| Daily with cash | 42.52% | 41.97% | 27.86% | +1.23 pp |
| Daily long or short | 45.63% | 40.14% | 29.02% | +2.47 pp |
| Separated with cash | 49.26% | 49.24% | 36.43% | +5.39 pp |
| Separated long or short | 71.24% | 63.79% | 44.94% | +9.06 pp |

All three annual ridge fits per seed use final weights only. Separated ridge
receives market averages without named sectors. Separately, exchanging two
sector ETF blocks changed the sign of 17.67% of combined SAC requests in a
training-input sensitivity check. No trading return is implied.

[Sector report](sector-diagnostics-2026-12-29/README.md) ·
[Every symbol](sector-diagnostics-2026-12-29/symbols.csv) ·
[Seeds, costs, short attribution and drawdowns](sector-diagnostics-2026-12-29/breadth.json) ·
[All SAC pairs](sector-diagnostics-2026-12-29/probe.json) ·
[Protocol](../configs/experiments/sector_diagnostics.json) ·
[Offline explorer](../docs/sector-diagnostics.md).

## Lagged VIX and downside risk · December 29, 2026

**0/3 seeds passed.** VIX reduced probability error by 1.22% over
realized volatility alone, but just 0.25% over the stronger price
model. Short-side error rose 0.21% versus the stronger model.
No sizing or trading. The [last trading comparison](directional-choice-2026-12-27/README.md)
remains unchanged.

[Report](vix-risk-2026-12-29/README.md) ·
[All seeds](vix-risk-2026-12-29/evaluation.json) ·
[Protocol](../configs/experiments/vix_risk.json).

## 85 additional stocks · December 27, 2026

**Separated ridge with long or short requests earned 44.94% versus
30.14% holding** on stocks outside the fit. It beat holding on 61 of
85 stocks after averaging seeds. Its cumulative lead was just 0.44
points at the end of 2019. These are reused January 2018 to December 2,
2020 dates. The original drawdown failure stands. No additional ETFs.

| Model | Net by seed 11 / 23 / 37 | Mean | Drawdown | Ahead | Decliners positive overall and short |
| --- | --- | ---: | ---: | ---: | ---: |
| Holding | — | 30.14% | −43.10% | — | — |
| One session | 23.91 / 33.00 / 30.51% | 29.14% | −43.06% | 43/85 | 3/24 |
| Daily with cash | 24.71 / 28.12 / 30.74% | 27.86% | −43.37% | 36/85 | 3/24 |
| Daily long or short | 29.11 / 28.26 / 29.68% | 29.02% | −45.35% | 34/85 | 4/24 |
| Separated with cash | 29.05 / 36.97 / 43.27% | 36.43% | −42.43% | 51/85 | 13/24 |
| Separated long or short | 36.83 / 45.05 / 52.93% | 44.94% | −45.07% | 61/85 | 8/24 |

[Report](directional-choice-2026-12-27/README.md#transfer-to-85-additional-stocks)
· [Chart](directional-choice-2026-12-27/transfer.png) ·
[Curves and dataset](directional-choice-2026-12-27/transfer.json) ·
[Protocol](../docs/model-roadmap.md#transfer-check-for-both-action-sets).
No selection, training, Colab charge or redundant staging.

## Removing voluntary cash · December 27, 2026

**Separated ridge returned 70.09% versus 56.45% holding. Zero of three
seeds passed.** Average maximum drawdown was 2.56 points worse than
holding, beyond the fixed 2-point allowance. The models could request
long or short. Stops and mandatory exits stayed active. The same dates,
assets and metric definitions as the SwingTrend table apply.

| Frozen predictor | Net by seed 11 / 23 / 37 | Mean | Stocks | ETFs | Drawdown | Short contribution | Decliners positive overall and short |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Daily | 45.74 / 43.48 / 45.14% | 44.79% | 45.63% | 40.14% | −40.29% | +0.17 pp | 0/2 each |
| Separated | 65.07 / 63.60 / 81.62% | 70.09% | 71.24% | 63.79% | −38.61% | +9.37 pp | 1/2 each |

[All results](directional-choice-2026-12-27/README.md) ·
[Chart](directional-choice-2026-12-27/returns.png) ·
[Curves and dataset](directional-choice-2026-12-27/evaluation.json) ·
[Protocol](../configs/experiments/directional_choice.json) ·
[Matched controls](eligible-carry-2026-12-25/README.md).
Frozen annual fits only. No selection, new training, staging or Colab use.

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

Colab CPU session `rl-stocks-cpu-ba759079bbb8` used an estimated
0.004691 units with 0.00 measured. The ledger reached 42.396848 units.
Colab confirmed 199.74 units and zero active sessions.
[Cleanup](vix-risk-2026-12-29/cleanup.json) removed 9,918,104 bytes
of redundant staging. All nine models and the archive were retained.

The sector diagnostic added zero Colab units. A December 30 check confirmed
199.74 units and no assignments. Cleanup removed 66 verified redundant files
(24,814,516 bytes). All raw archives, models and verified summaries remain.

Check the forward campaign before new observations. Keep the failed risk models
out of sizing, sentiment disabled, the interrupted PPO/TRPO replay stopped and
the retired test closed. Any new model must pass the time concentration and
drawdown checks before prospective confirmation.
