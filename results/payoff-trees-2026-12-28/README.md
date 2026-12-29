# Predicting the net advantage of long over short

**Closed with zero of three seeds passing.** The shallow trees raised
squared error by 1.95% against separated ridge and 1.54% against the
historical mean. They trailed both references in all three years on
average. **2020 accounted for 89.11% of the extra squared error versus
ridge** despite contributing only 6,032 of 19,110 outcomes per seed.

## Matched forecast errors

Mean squared error in squared fractional returns multiplied by one
million for readability. Lower is better. The historical mean uses
only training outcomes released before the year's first decision.
The last two columns show the reduction in error from using trees.
Negative values indicate deterioration.

| Seed | Historical | Ridge | Trees | vs historical | vs ridge |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 1294.30 | 1290.61 | 1309.58 | −1.18% | −1.47% |
| 23 | 1294.30 | 1289.74 | 1317.32 | −1.78% | −2.14% |
| 37 | 1294.30 | 1286.93 | 1315.89 | −1.67% | −2.25% |
| Mean | 1294.30 | 1289.09 | 1314.26 | −1.54% | −1.95% |

| Year | Historical | Ridge | Trees | Tree direction correct | Tree short correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 881.03 | 882.68 | 887.67 | 52.88% | 1,073 / 2,050 |
| 2019 | 535.62 | 533.42 | 536.44 | 55.95% | 985 / 2,084 |
| 2020 | 2565.49 | 2549.61 | 2620.67 | 49.09% | 1,482 / 3,665 |

The strongest single date for the trees against each control was March
2, 2020. The strongest months were October 2019 against ridge and April
2020 against history. Removing outcomes touching the strongest date or
the strongest month left both comparisons behind. No seed achieved the
required 1% error reduction or two better years against both controls.

## Direction and short calls

Across all seeds and years, the historical mean picked long every time
and was correct 53.99% of the time. Ridge chose the higher payoff in
54.11% of cases and the trees in 52.74%. Of the 7,799 tree short calls,
3,540 were correct (45.39%), compared with 4,492 of 8,915 for ridge
(50.39%). Shared market dates and repeated labels across seeds limit
independence. Correct means the higher simulated payoff from flat
after costs. Both payoffs may be negative.

There were no continuous account simulations for this model. Returns,
drawdown, profitable shorts and stock or ETF trading results are
unavailable. The [last matched account study](../directional-choice-2026-12-27/README.md)
remains unchanged and failed the drawdown requirement.

## Verification and cleanup

The [protocol](../../configs/experiments/payoff_trees.json) and
[method](../../docs/model-roadmap.md#payoff-tree-comparison) were committed
at `e265247` before allocation. All nine final exports and nine previous
ridge models reproduced their predictions on the same training-only
panel of 22 stocks and four ETFs. Entry dates run from January 2, 2018
through December 1, 2020 with the last scheduled exit on December 2.
There was no checkpoint search, later data access or promotion.

Colab CPU `rl-stocks-cpu-1ecad4af7ee4` used Python 3.13.18 at 0.08 units
per hour. Measured debit was 0.01, estimated usage 0.007217 and ledger
total 42.392158 units. The account showed 199.74 remaining with zero
active sessions after verified shutdown. [Cleanup](cleanup.json)
removed 21,176,888 bytes of duplicate upload and partial log data.
The temporary checkout was removed. The nine exports and final archive
are retained. The [evaluation](evaluation.json) reproduced byte for byte
after cleanup.

## What drove the extra error?

**96.79% of the extra squared error versus ridge came from forecasting
the movement shared by all 26 instruments.** This share was 96.20% on
stocks alone and 96.31% excluding entries or scheduled exits in March
2020. ETFs and the March shock do not explain the result on their own.

The table shows reductions in squared error relative to the same
historical mean forecast. Positive numbers indicate improvement.
Pool squared errors over all 735 entry dates and three seeds. Excluding
March leaves 712 dates.

| Sample | Shared, ridge | Shared, trees | Within date, ridge | Within date, trees |
| --- | ---: | ---: | ---: | ---: |
| Full panel | +0.65% | −3.04% | +0.14% | +0.01% |
| 22 stocks | +0.60% | −3.11% | +0.14% | +0.01% |
| Outside March 2020 | +0.91% | −2.78% | +0.14% | +0.01% |
| 2018 | −0.63% | −1.69% | +0.19% | +0.04% |
| 2019 | +1.32% | −0.45% | −0.04% | −0.005% |
| 2020 | +0.95% | −3.79% | +0.18% | +0.01% |

Trees moved their common forecast farther from the historical mean
than ridge. On the full panel those deviations had a negative summed
product with the actual deviations. Their magnitude and direction both
contributed to the miss. In 2018 and 2019 the product was positive,
but too small to offset the cost of forecast movement. Both models
added little information about differences between instruments.

The [component audit](components.json) reproduced every published mean
squared error for both models and the reference. The [method](../../docs/model-roadmap.md#payoff-forecast-error-attribution)
was committed at `32d8190`. Repeat verification on December 29 matched
the original file. No new fit, decision, later data, charge or staging.
