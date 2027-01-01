# Latest research statistics

**No model has passed multi-seed and prospective confirmation.** No orders.
Last completed comparison on December 31, 2026.
Start with the [current plan](../docs/model-roadmap.md#current-plan--december-29).
The [dated index](README.md) retains earlier outcomes and failed hypotheses.

## Five-session leave-long interaction ridge · December 31

**Seed 11 passed the declared 2018–2020 historical screen (deterministic repeats 23 and 37 matched).**
The 2018–2020 candidate returned 59.49% net versus 56.45% holding, 54.16%
always long, 59.49% for the frozen linear leave-long parent, and 66.39% for
the reproduced one-day control. Stock mean excess was −1.11 points, ETF mean
excess was +25.82 points, and median stock excess was +0.24 points. Stock mean
maximum drawdown improved to −38.35% versus −36.40% holding (a 1.95-point gap,
within the 2-point allowance) and ETF mean drawdown was −33.74% versus −34.07%
holding. Rising-year excess was −1.30 points in 2019 and +2.93 points in 2020.

Exploratory 2021–November 2023 net beat holding overall at 31.55% versus 30.60%
(+0.95 points; stocks 34.08% versus 32.63%, ETFs 17.61% versus 19.47%). Under
the reporting-only zero-fee replay (`fee_bps = 0.0, impact_bps = 2.0`), net
returns were 60.51% versus 56.47% holding (+4.04 points) on 2018–2020 and
32.01% versus 30.61% (+1.40 points) on 2021–2023. Neither window met the
separate +5-point annualized profitability goal across both stocks and ETFs
(2018–2020 annualized excess: −0.28 points on stocks, +6.50 points on ETFs).
Closed-form ridge repeats are deterministic rather than independent stochastic
seeds, and no prospective confirmation on fresh unseen sessions has run. No
newer market data, promotion or orders. Colab CPU session
`rl-stocks-cpu-8be4697452ef` stopped and verified on Python 3.13.18. Measured
charge 0.01 units (estimated 0.007663), bringing project use to 42.53493914.

[Comparison and robustness](leave-long-interaction-2026-12-31/README.md) ·
[Every ticker](leave-long-interaction-2026-12-31/symbols.csv) ·
[Evaluation](leave-long-interaction-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/leave_long_interaction.json) ·
[Verified cleanup](leave-long-interaction-2026-12-31/cleanup.json).

## Five-session leave-long ridge · December 31

**Seed 11 failed the stock drawdown gate.** The 2018–2020 candidate
returned 59.49% net versus 56.45% holding, 54.16% always long and
66.39% for the reproduced one-day control. Stock mean maximum drawdown
was −38.74% versus −36.40% holding. The gap was 2.33 points against
a 2-point allowance. Median stock excess was +2.01 points. The annualized
lead was −0.09 points on stocks and +5.52 points on ETFs. One of two
declining stocks had both positive total and positive short P&L.

Exploratory 2021–November 2023 net was 30.53% versus 30.60% holding.
Neither window met the full profitability goal. No newer market data,
repeats, fee replay, promotion or orders. The linear study is closed.
A separate interaction hypothesis is registered only. Colab CPU session
`rl-stocks-cpu-d75f5fbafcd8` stopped after fitting on Python 3.13.18.
The ledger charged 0.00519436 units, bringing project use to 42.52493914.

[Comparison and robustness](leave-long-2026-12-31/README.md) ·
[Every ticker](leave-long-2026-12-31/symbols.csv) ·
[Evaluation](leave-long-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/leave_long.json) ·
[Verified cleanup](leave-long-2026-12-31/cleanup.json).

## Short-permission screen · December 31

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%. The short-permission candidate
returned 52.82%. Candidate stock excess was −3.16 points and ETF excess
was −6.25 points. Median stock excess was −7.96 points. Candidate stock
mean drawdown was −39.91% versus −36.40% for holding. The 2019 rising-year
excess was −2.82 points. Reused 2021–2023 holding was 30.60%; control
5.06%; candidate 17.36%. The hypothesis is closed without seeds 23 or 37.
No promotion and no default-simulator change. Frozen 2026 observations
were not used to choose or score this screen. Colab CPU session
`rl-stocks-cpu-018b4c3ad7ff` fitted and evaluated seed 11 in Python
3.13.18. The owned session stopped. Project units 42.51974477568932.

[Comparison report](short-permission-2026-12-31/README.md) ·
[Every ticker](short-permission-2026-12-31/symbols.csv) ·
[Evaluation](short-permission-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/short_permission.json).

## Frozen latest-year observation · December 31

**This diagnostic cannot pass a screen or select a model.** Holding
returned 12.21% on completed 2026 sessions through December 30. The
frozen seven-feature ridge returned 1.86%. Learned exposure returned
1.97% with smaller drawdown. The SPY-context ridge returned 2.54%.
The frozen hold-or-switch candidate returned 7.99% with mean 43.7
switches. December 30 is included because Yahoo later published a
finite close. December 31 is not yet a completed session. No fitting,
selection, promotion or orders. The last completed comparison is the
failed seed-11 hold-or-switch screen.

[Observation report](latest-year-observation-2026-12-31/README.md) ·
[Every ticker](latest-year-observation-2026-12-31/symbols.csv) ·
[Evaluation](latest-year-observation-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/latest_year_observation.json).

## Hold-or-switch screen · December 31

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%. The hold-or-switch candidate
returned 62.29%. Candidate stock excess was +2.73 points and ETF excess
was +22.89 points. Median stock excess was +0.99 points. Candidate stock
mean drawdown was −38.86% versus −36.40% for holding, a 2.46-point gap.
The 2019 rising-year excess was −8.71 points. Reused 2021–2023 holding
was 30.60%; control 5.06%; candidate 12.31%. The hypothesis is closed
without seeds 23 or 37. No promotion and no default-simulator change.
Colab CPU session `rl-stocks-cpu-37e2898b88f0` fitted and evaluated seed
11 in Python 3.13.18. The owned session stopped. Project units
42.51381389247246.

[Comparison report](hold-switch-2026-12-31/README.md) ·
[Every ticker](hold-switch-2026-12-31/symbols.csv) ·
[Evaluation](hold-switch-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/hold_switch.json).

## Frozen 2026 observation · December 31

**This diagnostic cannot pass a screen or select a model.** Holding
returned 13.35% on completed 2026 sessions through December 29. The
frozen seven-feature ridge returned 2.83%. Learned exposure returned
2.61% with smaller drawdown. The SPY-context ridge returned 3.48%.
December 30 was excluded because Yahoo had not yet published a finite
close. The later latest-year observation includes that completed
session. No fitting, selection, promotion or orders. The last completed
comparison is the failed seed-11 hold-or-switch screen.

[Observation report](current-year-observation-2026-12-31/README.md) ·
[Every ticker](current-year-observation-2026-12-31/symbols.csv) ·
[Evaluation](current-year-observation-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/current_year_observation.json).

## SPY-context screen · December 31

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%. The SPY-context candidate
returned 41.31%. Candidate stock excess was −14.94 points and ETF excess
was −16.27 points. Median stock excess was +6.98 points. Candidate ETF
mean drawdown was −34.14% versus −34.07% for holding. Reused 2021–2023
holding was 30.60%; control 5.06%; candidate 6.47%. The hypothesis is
closed without seeds 23 or 37. No promotion and no default-simulator
change. Colab CPU session `rl-stocks-cpu-dc84e0ed67fb` fitted and
evaluated seed 11 in Python 3.13.18. The owned session stopped. Project
units 42.50855267767709.

[Comparison report](spy-context-2026-12-31/README.md) ·
[Every ticker](spy-context-2026-12-31/symbols.csv) ·
[Evaluation](spy-context-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/spy_context.json).

## Drawdown-exposure screen · December 31

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The seven-feature control returned 66.39%. The learned-exposure candidate
returned 25.29% with mean absolute exposure 0.64. Candidate stock excess
was −36.05 points and ETF excess was −4.34 points. Candidate ETF mean
drawdown improved to −19.11% versus −34.07% for holding, but the return
gates failed. The fixed overlay diagnostic returned 34.17% and cannot
pass. Reused 2021–2023 holding was 30.60%; control 5.06%; candidate
−0.72%. The hypothesis is closed without seeds 23 or 37. No promotion
and no default-simulator change. Colab CPU session
`rl-stocks-cpu-b33938ebe86b` fitted and evaluated seed 11 in Python
3.13.18. The owned session stopped. Project units 42.503088784063536.

[Comparison report](drawdown-exposure-2026-12-31/README.md) ·
[Every ticker](drawdown-exposure-2026-12-31/symbols.csv) ·
[Evaluation](drawdown-exposure-2026-12-31/evaluation.json) ·
[Protocol](../configs/experiments/drawdown_exposure.json).

## Post-rewrite usage docs and unused-file cleanup · December 30

Getting-started and category guides now document the unified `rl-stocks`
CLI, derived panel cache and rewrite wrappers. The research loop, model
roadmap, plan and remaining command guides now point to those commands.
Unused tracked `improve.md` was removed. Earlier study results are
unchanged. No Colab allocation, fitting, promotion or orders. The last
completed comparison remains the failed seed-11 open-hold screen.

[Cleanup record](post-rewrite-docs-2026-12-30/README.md) ·
[CLI usage](../docs/cli.md).

## Section 8 structural rewrite · December 30

Engineering evidence, not a new trading result. Closed studies were
reproduced without refitting. Local and Colab CPU replays matched the
published execution-gap and expanded-transfer files. The first parallel
Colab launch stopped one owned session after isolated metering; the
sequential execution-gap retry then matched. All three owned sessions
stopped. Project units 42.49742303475275. No fitting, promotion or orders.
The last completed comparison remains the failed seed-11 open-hold screen.

[Rewrite record](structural-rewrite-2026-12-30/README.md).

## Pre-rewrite cleanup · December 30

Removed verified duplicate staging checkouts, upload archives and
regenerable caches. Unique December 30 sessions now live under
`artifacts/colab/`. Closed study results are unchanged. Observed free
space increased by 1.62 GiB. No Colab allocation, rewrite, fitting or
orders.

[Cleanup record](pre-rewrite-cleanup-2026-12-30/README.md).

## Open-hold supervised and PPO comparison · December 30

**Seed 11 failed the declared 2018–2020 screen.** Holding returned 56.45%.
The supervised ridge returned 66.39% and beat holding on mean net return,
but ETF mean drawdown was 2.75 points worse than holding. PPO selected
and final weights both returned 37.14%. Always-long under the open-hold
contract returned 54.16%, matching the earlier path without the 20-session
exit. Reused 2021–2023 holding was 30.60%; supervised 5.06%; PPO 8.74%.
The hypothesis is closed without seeds 23 or 37. No promotion and no
default-simulator change. Colab CPU session `rl-stocks-cpu-a351f82bbfe0`
completed in Python 3.13.18. Three earlier owned sessions stopped after
engineering failures. All four owned sessions stopped. Project units
42.471477445455. After publication, cleanup removed the verified
duplicate upload archive.

[Comparison report](open-hold-compare-2026-12-30/README.md) ·
[Every ticker](open-hold-compare-2026-12-30/symbols.csv) ·
[Evaluation](open-hold-compare-2026-12-30/evaluation.json) ·
[Protocol](../configs/experiments/open_hold_compare.json).

## Always-long execution gap · December 30

**Always-long under the current simulator returned 43.28% on 2018–2020.**
Matched holding returned 56.45%. Disabling the 20-session exit recovered
83% of that 13.18-point deficit. Disabling target-zone exits did not.
Disabling both left always-long at 55.79%. Stocks and ETFs both trailed
holding under the current simulator, so always-long did not match
holding. The declared next study is a versioned simulation contract.
Reused 2021–2023 holding was 30.60%; current always-long 26.37%; neither
constraint 30.58%. No promotion and no default-simulator change. Colab
CPU session `rl-stocks-cpu-415df26516fa` matched the local replay. The
first allocation failed after a decision-reader bug. Both owned sessions
stopped. Project units 42.420196812.

[Gap report](execution-gap-2026-12-30/README.md) ·
[Every ticker](execution-gap-2026-12-30/symbols.csv) ·
[Replay](execution-gap-2026-12-30/replay.json) ·
[Protocol](../configs/experiments/execution_gap.json).

## Frozen 22-stock transfer · December 30

**All six frozen models trailed holding on the 20 full-history November
stocks.** Holding returned 66.84%. Policy trees came closest at 65.08%
with mean drawdown −35.82% versus −45.09% for holding. Separated long/short
ridge earned 54.73%. The two shorter listings, DOW and FOX, are reported
separately: holding 6.37%, and every model beat that shorter holding path.
No fitting, reselection or promotion. Colab CPU session
`rl-stocks-cpu-b81c4f8901e5` matched the local replay. The first allocation
stopped after the peer-kernel expiry rejected a 7,200-second deadline.
Both owned sessions stopped. Project units 42.412564597.

[Transfer report](expanded-transfer-2026-12-30/README.md) ·
[Every ticker](expanded-transfer-2026-12-30/symbols.csv) ·
[Replay](expanded-transfer-2026-12-30/replay.json) ·
[Protocol](../configs/experiments/expanded_transfer.json).

## Frozen observation · December 30

[Registered all nine original PPO and SAC checkpoints](forward-shadow-2026-12-30/README.md)
at 01:37 UTC from clean source `8e2f96d`. The 234 input and action checks
passed. Yahoo lacked the December 29 close for all 37 symbols in the warmup
request. Zero decisions, zero settled sessions, no returns yet. The first
eligible collection is December 30 at 21:15 UTC. No backfill or orders.

## Sector forecasts · December 30

**0/3 passed.** Other sectors increased squared error by 0.82% over each
sector plus SPY. Error rose 0.829%, 0.874% and 0.757% for seeds 11, 23
and 37. Only XLP and XLF improved on the mean. The separate all-11
comparison worsened by 13.32%. One final fit per fold, no trading.

[Forecast study](sector-leads-2026-12-30/README.md) · [All pairs](sector-leads-2026-12-30/pairs.csv) ·
[Errors and data identity](sector-leads-2026-12-30/evaluation.json) · [Protocol](../configs/experiments/sector_leads.json).

## Policy trees · December 30

**0/3 passed.** Separated ridge still led on mean return across the six
models. Only four sectors had the same winner on both stock panels.
Policy trees led real estate and utilities on both. Excluding real estate
left the trees 0.86 points behind on the other additional stocks. Removing
March 2020 instead left an 11.56-point deficit.

| Group | Net for seeds 11 / 23 / 37 | Mean | Holding | Drawdown vs hold | Short contribution | Ahead in every seed |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Original 22 stocks | 45.20 / 46.43 / 55.21% | 48.94% | 58.15% | −26.33 / −36.40% | +0.05 pp | 6 |
| Four ETFs | 27.76 / 29.92 / 42.19% | 33.29% | 47.15% | −25.02 / −34.07% | +0.55 pp | 1 |
| Other 85 stocks | 29.66 / 32.10 / 35.46% | 32.40% | 30.14% | −34.92 / −43.10% | +0.31 pp | 36 |

One final fit per year and seed. On the 24 declining additional stocks,
1, 0 and 5 earned positive net and positive short P&L respectively.
Training-window evidence only. No promotion.

[All six models](policy-trees-2026-12-30/README.md) ·
[By ticker](policy-trees-2026-12-30/symbols.csv) · [By sector](policy-trees-2026-12-30/sectors.csv) ·
[Curves](policy-trees-2026-12-30/returns.png) · [All fits and dataset](policy-trees-2026-12-30/evaluation.json) ·
[Protocol](../configs/experiments/policy_trees.json).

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

Colab CPU session `rl-stocks-cpu-8be4697452ef` stopped and verified.
Measured charge 0.01 units against 0.007663 estimated. The ledger reached
42.53493914 units. Colab confirmed zero active assignments and 0.00/hr rate.
[Cleanup](leave-long-interaction-2026-12-31/cleanup.json) removed 90,430,692
verified duplicate archive bytes and the temporary staging checkout while
retaining extracted completion/evaluation evidence and the shared ledger.

Keep retired 2024+ data out of selection, sentiment and failed risk models
disabled, and broker orders off. Prospective shadow confirmation on fresh
unseen sessions is required before any model promotion; addressing the
risk-neutral `2x` cash-versus-short target collinearity and state-aware exit
continuation remain separate future hypotheses toward the +5-point annualized
excess goal.
