# Can separated ridge flag likely forecast errors?

**Only weakly.** When the forecast cleared the existing switching margin,
accuracy rose on all three groups. Long positions also won more often
on those same observations. The advantage over predicting long every
time was just 0.37 percentage points on the original stocks, 0.72 on
the ETFs and 0.29 on the additional stocks. Keep the existing margin
unchanged. This check gives no basis for using confidence to size trades.

## Accuracy on matched observations

Each forecast picks which of two simulated positions from flat will
leave more money after costs. Both enter next open and exit by the
following open. A correct call can still lose money. The always-long
column scores the same question on the same observations. See the
[separate trading results](../directional-choice-2026-12-27/README.md)
for continuous account returns versus holding.

| Group | Forecast | Count | Correct | Always long correct | Correct on short calls | Short calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 22 original stocks | Decisive | 19,486 | 55.43% | 55.06% | 59.68% | 377 |
| 22 original stocks | Uncertain | 29,024 | 52.26% | 52.49% | 49.52% | 7,014 |
| 4 ETFs | Decisive | 3,044 | 59.82% | 59.10% | 66.18% | 68 |
| 4 ETFs | Uncertain | 5,776 | 55.96% | 55.23% | 51.44% | 1,456 |
| 85 additional stocks | Decisive | 82,597 | 53.75% | 53.46% | 59.82% | 1,222 |
| 85 additional stocks | Uncertain | 104,828 | 52.15% | 51.72% | 50.97% | 23,225 |

Decisive means the difference between expected long and short payoffs
exceeded the standard deviation of the 16 paired differences plus six
basis points in either direction. In uncertain cases the policy keeps
its prior request. Here we still score the raw forecast. Ties earn no
credit. Pool counts across seeds 11, 23 and 37. Each seed contributes
81,585 observations across 735 entry dates. The same date, instrument
and label recur across seeds. Market shocks affect many symbols at once.

## Stability

| Group | Decisive accuracy, seed 11 | Seed 23 | Seed 37 | Outside June, pooled | Outside June, always long |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original stocks | 55.46% | 55.23% | 55.60% | 55.35% | 55.12% |
| ETFs | 59.92% | 58.94% | 60.50% | 59.66% | 59.12% |
| Additional stocks | 53.50% | 53.77% | 53.97% | 53.57% | 53.43% |

Excluding trades with entry or scheduled exit in June 2020 left a
0.14-point advantage on additional stocks. Decisive short calls there
were correct 51.62% in 2018, 52.61% in 2019 and 69.37% in 2020 through
December 2. The [cluster audit](../monthly-excess-2026-12-28/README.md#how-often-were-most-accounts-short)
illustrates the limited number of broad short opportunities.

The extra stocks were absent from fitting, but the dates were reused.
This cannot rule out overfitting to market conditions or survivorship
bias. The ensemble measures disagreement. It has no access to current
news or to future outcomes and cannot certify its own reliability.

## Verification

[Method](../../docs/model-roadmap.md#forecast-reliability) committed at
`e37db96` before running. [All folds and counts](diagnostic.json)
reproduced byte for byte twice. Restored nine annual separated fits
from the [original comparison](../eligible-carry-2026-12-25/README.md)
and matched all 19,110 original labels exactly. The terminal entry on
December 2 lacks a subsequent exit and is excluded. No new training,
model selection, trading, Colab use or staging. No retired dates.
