# Latest research statistics

Latest comparison and training verified December 29, 2026.
**No model has passed multi-seed and prospective confirmation.**
No trading approval. Owned Colab shutdown verified.

## Lagged VIX and downside risk · December 29, 2026

**0/3 seeds passed.** VIX reduced probability error by 1.22% over
realized volatility alone, but just 0.25% over the stronger price
model. Short-side error rose 0.21% versus the stronger model.
No sizing or trading. The [last trading comparison](directional-choice-2026-12-27/README.md)
remains unchanged.

[Report](vix-risk-2026-12-29/README.md) ·
[All seeds](vix-risk-2026-12-29/evaluation.json) ·
[Protocol](../configs/experiments/vix_risk.json).

## Shared forecast errors · December 29, 2026

**96.79% of the trees’ extra squared error versus ridge came from
the movement shared by all 26 instruments.** The share was 96.31%
after excluding March 2020. Neither model explained much of the
difference between stocks on the same day.
[Breakdown](payoff-trees-2026-12-28/README.md#what-drove-the-extra-error)
· [All folds](payoff-trees-2026-12-28/components.json).
Verified frozen replay only. No new trades, training, charges or staging.

## Long versus short payoff trees · December 28, 2026

**Closed with 0/3 passing seeds.** Trees increased squared error by
1.95% against separated ridge and 1.54% against past means. In 2020
they picked the better side in 49.09% of cases and got 40.44% of short
calls right. Continuous simulation was conditional on a forecast pass.
The [last trading comparison](directional-choice-2026-12-27/README.md)
remains unchanged.

[Results](payoff-trees-2026-12-28/README.md) ·
[All seeds](payoff-trees-2026-12-28/evaluation.json) ·
[Protocol](../configs/experiments/payoff_trees.json).

## Forecast reliability · December 28, 2026

**Decisive forecasts added just 0.29 percentage points of accuracy**
over always predicting long on the same additional stocks. The margin
was 0.37 points on the original stocks and 0.72 points on ETFs.
Excluding June 2020 reduced the extra-stock margin to 0.14 points.
These are forecasts of the better side after costs. No new account
returns, sizing decision, training, Colab charges or temporary staging.
[Results](forecast-reliability-2026-12-28/README.md) ·
[All seeds](forecast-reliability-2026-12-28/diagnostic.json) ·
[Last trading comparison](directional-choice-2026-12-27/README.md).

## Majority short inventory · December 28, 2026

Separated ridge held most accounts short at the preceding close on
**nine distinct dates** in the original group and **eight** in the
additional group across all seeds. On those dates excluding June 11,
net excess totaled +7.67 and +2.94 points respectively, averaged across
seeds. These clustered events provide little independent evidence.
[Details](monthly-excess-2026-12-28/README.md#how-often-were-most-accounts-short)
· [Every seed](monthly-excess-2026-12-28/short-clusters.json).
Frozen replay only. No new training, trading changes or Colab usage.

## June 11 attribution · December 28, 2026

**A single session accounted for 97.54% of the original lead and
64.70% of the lead on additional stocks.** Separated ridge was already
short at the previous close in 68/78 and 184/255 accounts across seeds.
Its net short contributions on June 11 were +6.88 and +4.98 points of
original capital respectively. Excluding just that day's contribution
leaves +0.34 and +5.22 points over holding. All later trades remain fixed.
[All seeds](monthly-excess-2026-12-28/README.md#june-11-accounted-for-most-of-the-lead)
· [Daily evidence](monthly-excess-2026-12-28/june.json). No new trade,
fit, charge or staging.

## Trading gains by month · December 28, 2026

**June 2020 accounted for 14.80 points of the 13.64-point lead** on
the original 26 instruments for separated ridge without voluntary cash.
Excluding June's contribution leaves −1.16 points versus holding and
+2.65 points on the 85 additional stocks. Without the three strongest
monthly contributions all six seed results trail holding. This is an
arithmetic sensitivity check with all other fills fixed. No new decision,
fit, charge or staging.

[Report](monthly-excess-2026-12-28/README.md) ·
[Chart](monthly-excess-2026-12-28/monthly.png) ·
[All 24 curves](monthly-excess-2026-12-28/diagnostic.json).

## Cross-stock breadth · December 28, 2026

**0 of 3 seeds passed.** Breadth trees reduced squared risk forecast
error by 6.49% versus annual historical frequencies and 0.0304% versus
volatility alone. Error increased by 0.96% versus the earlier full trees.
The short-side error rose by 0.36% versus volatility alone. No trading,
sizing, checkpoint selection or account performance metrics in this study.

| Seed | Historical | Volatility | Earlier full trees | Breadth |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.081822 | 0.076499 | 0.075674 | 0.076691 |
| 23 | 0.081822 | 0.076507 | 0.075948 | 0.076495 |
| 37 | 0.081822 | 0.076592 | 0.075724 | 0.076343 |

[Results](breadth-risk-2026-12-28/README.md) ·
[All folds and dataset](breadth-risk-2026-12-28/evaluation.json) ·
[Protocol](../configs/experiments/breadth_risk.json).

## Inherited position audit · December 28, 2026

[Actual opening balances](session-trees-2026-12-28/README.md#inherited-position-audit--december-28-2026)
and simulated flat entries disagreed on 418 of 57,330 loss labels for
separated ridge. The loss rate for trades touching March moved from
34.89% to 34.95%. The starting position explains little of the gap.
[All six paths](session-trees-2026-12-28/inherited-risk.json). No new
model, trading decisions, charges or staging.

## Shared stock risk · December 28, 2026

[Long losses of 2% or more](session-trees-2026-12-28/README.md#shared-stock-losses--december-28-2026)
occurred in 8.92% of trades and on 38.99% of distinct peer trades given
a loss on the same date. The lagged 20-date frequency beat historical
rates overall but trailed both tree models in every year on both sides.
[All seed and date comparisons](session-trees-2026-12-28/shared-risk.json).
No fit, trading change, Colab charge or redundant files.

## Shallow loss probability trees · December 28, 2026

**1 of 3 seeds passed.** The full trees improved Brier error by 7.38%
versus historical frequencies and 10.75% versus logistic regression.
The gain over volatility alone was 0.9808%, below the 1% requirement.
For March 2020 entries and exits, predicted long loss probability averaged
19.67% against 34.95% observed. No sizing experiment or trading promotion.
Final fits only. Trading metrics are unavailable for this forecast study.

| Seed | Historical | Full logistic | Volatility trees | Full trees |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.081822 | 0.084593 | 0.076499 | 0.075674 |
| 23 | 0.081822 | 0.084908 | 0.076507 | 0.075948 |
| 37 | 0.081822 | 0.085228 | 0.076592 | 0.075724 |

[Results](session-trees-2026-12-28/README.md) · [Dataset and exports](session-trees-2026-12-28/evaluation.json)
· [Calibration](session-trees-2026-12-28/calibration.json) ·
[Protocol](../configs/experiments/session_trees.json).

## Calibration · December 28, 2026

[Verified forecasts](session-risk-2026-12-27/README.md#calibration-audit--december-28-2026)
averaged 88.49% risk against 29.83% observed when the model predicted
at least 75%. Overconfidence persisted outside March. [All bins](session-risk-2026-12-27/calibration.json)
reconcile to the original errors. No trading, fit, staging or charge.

## One-session downside risk · December 27, 2026

**Zero of three seeds passed.** Predicting a 2% net loss with separated
inputs reduced squared probability error by 1.98% versus volatility
alone and increased it by 3.77% versus eligible historical rates.
The full model's Brier scores were 0.084593, 0.084908 and 0.085228
for seeds 11, 23 and 37. The historical score was 0.081822. Both long
and short forecasts lagged history. No trade, return, drawdown or sizing
decision followed. Final fits only, with no checkpoint selection.

[All arms and years](session-risk-2026-12-27/README.md) ·
[Dataset and model identities](session-risk-2026-12-27/evaluation.json) ·
[Protocol](../configs/experiments/session_risk.json).

## Drawdown attribution · December 27, 2026

[All 1,332 accounts reconciled](drawdown-windows-2026-12-27/README.md).
For separated ridge without voluntary cash, 58/66 original stock accounts,
12/12 ETFs and 195/255 additional stock accounts reached their worst
trough in March 2020. Long positions accounted for almost all the losses.
The stock advantage accrued mostly in 2020. The original decision stands.
[Seed summaries and windows](drawdown-windows-2026-12-27/diagnostic.json).
No new fit, trading path, Colab charge or staging.

## 85 additional stocks · December 27, 2026

**Separated ridge with long or short requests earned 44.94% versus
30.14% holding** on stocks outside the fit. It beat holding on 61 of
85 stocks after averaging seeds. Its cumulative lead was just 0.44
points at the end of 2019. These are reused January 2018 to December 2,
2020 dates. The original drawdown failure stands. No additional ETFs.

| Model | Net by seed 11 / 23 / 37 | Mean | Drawdown | Ahead | Decliners positive overall and short |
| --- | --- | ---: | ---: | ---: | ---: |
| Holding | — | 30.14% | −43.10% | — | — |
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

## Exposure audit · December 27, 2026

[All 13 paths reconciled](exposure-timing-2026-12-27/README.md).
Separated ridge earned 49.26% versus 56.45% for holding. Its +16.79
points intraday did not cover −18.78 overnight, −2.83 in dividends
and −2.38 in costs. Stocks lagged by 8.88 points and ETFs led by 2.09.
Flat nights following cash requests accounted for −10.26 overnight
points. A policy change requires a separate replay. No new Colab usage.

## SwingTrend · December 27, 2026

**SwingTrend returned 47.10%, ridge 44.14% and holding 56.45%.**
[No seed passed](swingtrend-2026-12-27/README.md). All three improved
over matched ridge. No year beat both predictive references. The
[separate EMA/SMI study](ema-smi-2026-12-27/README.md) also failed.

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

Short contributions averaged +0.36 points for SwingTrend, but neither
model earned both positive total returns and positive short P&L on either
declining stock. No checkpoint selection or promotion occurred.

[Chart](swingtrend-2026-12-27/returns.png) · [Evaluation and dataset
identities](swingtrend-2026-12-27/evaluation.json) ·
[Protocol](../configs/experiments/swingtrend.json)

## Forecast overlap · December 27, 2026

The [four-predictor audit](indicator-overlap-2026-12-27/README.md)
found no eligible pair. EMA/SMI and SwingTrend forecasts had a mean
correlation of 0.983 and disagreed on 6.42% of requests. Separated
ridge made different requests more often but still missed the stock
target. No new policy was tested. No additional compute units were used.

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

Colab CPU session `rl-stocks-cpu-ba759079bbb8` used an estimated
0.004691 units with 0.00 measured. The ledger reached 42.396848 units.
Colab confirmed 199.74 units and zero active sessions.
[Cleanup](vix-risk-2026-12-29/cleanup.json) removed 9,918,104 bytes
of redundant staging. All nine models and the archive were retained.

Check the registered forward campaign's collection and observation
times before any new signal. Keep these risk models out of sizing,
sentiment disabled, the interrupted PPO/TRPO replay stopped and the
retired test closed.
