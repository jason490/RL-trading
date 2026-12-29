# Does implied volatility improve loss forecasts?

**VIX helped against realized volatility alone in all three seeds. It
failed the full comparison in all three.** Across both sides, VIX
reduced mean squared probability error by 7.61% against historical
frequencies, 1.22% against volatility alone and 0.25% against the
stronger separated price model. Each comparison required at least 1%.

## What improved?

Each cell is the mean Brier score for the probability of losing at
least 2% net from the next open through the following open. Lower is
better. The same 22 stocks and four ETFs were scored on 735 dates per
seed. Each decision has a short and a long label with modeled costs.
The prior uses only earlier available outcomes.

| Seed | Historical | Volatility | Separated prices | Volatility plus VIX |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.081822 | 0.076499 | 0.075674 | 0.075526 |
| 23 | 0.081822 | 0.076507 | 0.075948 | 0.075651 |
| 37 | 0.081822 | 0.076592 | 0.075724 | 0.075612 |
| Mean | 0.081822 | 0.076533 | 0.075782 | 0.075596 |

| Year | Historical | Volatility | Separated prices | Volatility plus VIX |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 0.067059 | 0.064698 | 0.064211 | 0.064237 |
| 2019 | 0.040201 | 0.040245 | 0.039719 | 0.039925 |
| 2020 through December 1 | 0.143001 | 0.128753 | 0.127473 | 0.126632 |

Against the volatility-only model the VIX inputs reduced short error
by 1.52% and long error by 0.92%. Against separated prices, long error
fell 0.71% but short error increased 0.21%. All seeds had worse short
forecasts than separated prices. The mean improved against separated
prices in 2020 alone. The pooled gains survived omission of the strongest
date and of March 2020. These checks cannot override the missed targets.

## Interpretation

This study used VIX to predict risk. No positions were sized or traded.
There is no new account return, drawdown or short profit estimate.
The [last trading comparison](../directional-choice-2026-12-27/README.md)
still failed its drawdown gate. No selection, tuning, prospective
confirmation, later evaluation dates or retired-test access.

The [audited snapshot](../vix-source-2026-10-25/README.md) covered all
2,496 training and forecast decision dates. Its previous and 21st-prior
session closes were aligned before constructing the 64,896 risk rows.
Availability is assumed at the next close plus 15 minutes. Historical
publication times, revisions and original universe membership remain
unverified. The [protocol](../../configs/experiments/vix_risk.json)
and [method](../../docs/downside-risk.md#lagged-implied-volatility)
were committed at `42d79af` before allocation.

## Verification and cleanup

All nine final exports and the 18 archived price controls matched
the registered folds and samples. The [evaluation](evaluation.json)
reproduced byte for byte after cleanup. Colab CPU
`rl-stocks-cpu-ba759079bbb8` ran on Python 3.13.18 at 0.08 units per
hour. Estimated use was 0.004691 units with 0.00 displayed debit.
The cumulative ledger reached 42.396848 units. Colab showed 199.74
units remaining and zero assignments after verified shutdown.
[Cleanup](cleanup.json) removed 9,918,104 bytes of verified upload
staging. The temporary checkout was removed. The archive and all nine
models remain available.
