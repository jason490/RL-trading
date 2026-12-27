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
