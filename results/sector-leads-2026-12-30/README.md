# Did other sectors improve forecasts? · December 30, 2026

**No reliable improvement.** Adding the other sectors to the target ETF's
own history and SPY increased squared prediction error by 0.82%. It was
worse in 2018, 2019 and 2020, and in each seed. Zero of three seeds passed.
The models responded to other sector inputs. Most responses hurt accuracy.

[Methods](../../docs/sector-leads.md) · [Protocol](../../configs/experiments/sector_leads.json) ·
[All outcomes and monthly errors](evaluation.json) · [All source and target pairs](pairs.csv)

![Error reductions by sector, with ranges across seeds](forecasts.png)

## What was measured?

At each close, predict the sector's return minus SPY's from the next open
to the following open. Inputs include six lagged overnight and intraday
measures per ETF. For each target compare two ridge regressions with the
same training dates, regularization and paired resamples. The own-sector
control sees its six relative measures plus SPY. The full model sees
these and every other sector. The prior predicts the training mean. Zero
predicts no difference from SPY.

The main panel contains 6,615 sector observations on 735 shared dates.
The last entry is December 1, 2020. One final ensemble per annual fold
and seed. Each model uses only outcomes available before its first
decision. No use of issuer classifications or validation and retired
test outcomes. Returns, drawdowns, trades and short profits do not apply
to this forecast-only comparison.

| Seed | Full RMSE | Own + SPY RMSE | Skill vs own | vs prior | vs zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 98.07 bp | 97.66 bp | −0.829% | −0.910% | −0.827% |
| 23 | 98.04 bp | 97.61 bp | −0.874% | −0.843% | −0.760% |
| 37 | 97.95 bp | 97.58 bp | −0.757% | −0.668% | −0.585% |
| Pooled losses | 98.02 bp | 97.62 bp | −0.820% | −0.807% | −0.724% |

Skill is the reduction in squared error. Root mean squared error is
expressed in basis points. Relative to own plus SPY, skill by year was
−0.915%, −0.807% and −0.794%. Only XLP and XLF improved on the seed
mean. The gain for XLF was under a tenth of a percent and changed sign
in one seed. The fifth and 95th percentiles of relative skill across
2,000 paired date resamples were −1.609% and −0.005%. Removing any single
favorable month or date could not restore the comparison.

Mean daily rank correlation was 0.027 for the full model, 0.034 for own
plus SPY, and 0.052 for the historical mean. Ranking sectors also showed
no advantage. The separate 2020 comparison including XLRE and XLC had
364 training dates and 232 forecast dates. All 11 sectors deteriorated.
Pooled error rose 13.32% versus own plus SPY. Its short training history
prevents isolating the impact of the two extra ETFs.

## How much did one sector matter to another?

For each source and target, reset just the source's inputs to their
training means. Keep the full model frozen. In the main panel the median
across pairs of mean absolute forecast movement was 2.42 basis points.
Only 24 of the 72 directed pairs improved pooled error when the source
was present, and five improved in all nine year and seed combinations.
The [table](pairs.csv) reports the 72 main and 110 extended pairs.
Positive error gain means the source helped relative to resetting its
inputs. Correlated signals, shared dates and multiple comparisons prevent
interpreting these as causal or independently confirmed links. No pairs
were selected or assigned trading actions.

## Evidence and next action

The [six-model trading comparison](../policy-trees-2026-12-30/README.md)
is unchanged. Keep these additional sector inputs out of trading. Check
frozen predictions on the 22 separately downloaded stocks next.

Training ran on Colab CPU `rl-stocks-cpu-cf4eae2a65b7` with Python 3.13.18
and source `15f0b37`. All 12 paired exports and native predictions verified.
Two replays agreed exactly. Shutdown verified. The account showed zero
assignments and 199.74 units. Measured 0.00, estimated 0.004151 units at
0.08 per hour, ledger 42.403909. [Cleanup](cleanup.json) removed 11,187,673
duplicate upload bytes after verification. The archive and all models remain.
