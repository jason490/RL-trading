# One-session downside probability · December 27, 2026

**Closed with 0 of 3 passing seeds.** Compared with historical frequencies,
the full model reduced error in 2018 and 2019 but lost that advantage in
2020. Pooled error rose by 3.77%. It fell by 1.98% against the
volatility-only model. Keep this forecast out of position sizing.

## Matched forecasts

Score each direction separately for a simulated net loss of at least 2%.
The trade starts from flat at the next open and ends by the following
open. Use 19,110 paired outcomes on 22 stocks and four ETFs between
January 2, 2018 and December 1, 2020. The last outcome was available
on December 2. Lower Brier scores mean smaller squared probability errors.
The historical rate is recomputed using only eligible past labels per
side before each year. All fits were final. No checkpoints were selected.

| Fold | Historical rate | Volatility only | Separated inputs |
| --- | ---: | ---: | ---: |
| 2018 | 0.067059 | 0.065159 | 0.064222 |
| 2019 | 0.040201 | 0.040009 | 0.039458 |
| 2020 through December 1 | 0.143001 | 0.160477 | 0.156661 |
| Pooled | 0.081822 | 0.086623 | 0.084910 |

| Seed | Volatility only | Separated | Error reduction vs volatility | Error reduction vs history |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.086393 | 0.084593 | +2.08% | −3.39% |
| 23 | 0.086400 | 0.084908 | +1.73% | −3.77% |
| 37 | 0.087075 | 0.085228 | +2.12% | −4.16% |

Long loss probability errors were 4.29% higher than the historical
reference and short errors were 3.29% higher. Against volatility alone
they were 1.82% and 2.12% lower, respectively. Relative to history,
the sum of squared errors increased by 118.02 overall. Excluding every
entry or exit touching March 2020 yielded a reduction of 21.39. Omitting
March cannot qualify a model intended to help during severe declines.

## Scope and preservation

[Protocol](../../configs/experiments/session_risk.json) and [method](../../docs/downside-risk.md#one-session-loss-forecasts)
committed at `4cd6104`. [Evaluation](evaluation.json) reproduced exactly
on a second pass. No trade selection, account return, matched holding
comparison, drawdown or short P&L applies to this probability-only test.
The [last trading comparison](../directional-choice-2026-12-27/README.md)
stands. Development and retired-test periods remained closed.

Colab CPU `rl-stocks-cpu-db58c14ed9f7` ran Python 3.13.18 at 0.08 units/hour.
Estimated use was 0.003408 units and the displayed debit was 0.00.
The cumulative ledger reached 42.367295 units. Colab confirmed shutdown,
zero active sessions and a 199.75 balance. Retained all 18 verified
exports and the archive. [Cleanup](cleanup.json) removed 18,418,097
bytes of redundant upload staging. Removed the temporary source checkout.

## Calibration audit · December 28, 2026

The separated model's highest risk estimates were overconfident. Across
both sides, forecasts averaging 88.49% in the highest band corresponded
to a 29.83% observed loss rate. These errors alone added 230.04 to summed
squared error versus historical loss rates. Gains at lower probabilities
partly offset that error.

| Predicted risk | Forecasts | Mean forecast | Observed loss rate | Excess squared error |
| --- | ---: | ---: | ---: | ---: |
| Below 5% | 59,617 | 3.09% | 3.58% | −9.93 |
| 5% to under 10% | 30,455 | 6.99% | 9.85% | −17.82 |
| 10% to under 25% | 16,165 | 14.94% | 16.50% | −71.48 |
| 25% to under 50% | 4,324 | 34.41% | 25.72% | −42.61 |
| 50% to under 75% | 1,756 | 62.15% | 29.27% | +29.83 |
| 75% or higher | 2,343 | 88.49% | 29.83% | +230.04 |

Counts include the same outcomes across three seeds. Error sums are
averaged across seeds. For March entries or exits the overall forecast
was 58.67% against 31.27% observed. Long risk averaged 55.04% against
34.95% observed and short risk 62.30% against 27.59%. Outside March
the overall forecast was 8.04% versus 8.11% observed, yet the highest
band still averaged 86.26% versus 30.55%. The volatility model also
overestimated risk in the highest band, predicting 88.69% against 26.88%.

[All bins and both sides](calibration.json) reconcile to every annual
error and both pooled scores. This is a descriptive check of fixed
probabilities. No recalibration, trade, later data, new training, charge
or redundant files. Compare a separate model with bounded leaf estimates
before considering further sizing work.
