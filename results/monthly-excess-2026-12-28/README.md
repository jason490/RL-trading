# How much of the lead came from June 2020?

**June was the strongest month for all three seeds of separated ridge
with long or short requests on both panels.** On the original panel
its 14.80 points exceeded the entire 13.64-point lead over holding.
The 85 additional stocks had 12.15 of their 14.80 points in June.
Removing the three largest monthly contributions leaves all six seed
results behind holding.

![Monthly contributions to net excess over holding](monthly.png)

## Sensitivity by panel

Each number is in percentage points of starting capital unless it
counts months. Average account curves across the three seeds first.
The months removed are determined separately for each row. The original
panel has 22 stocks and four ETFs. The other panel contains 85 stocks
outside the fits on the same dates. December 2020 ends on December 2.

| Panel | Policy | Full excess | Positive months | Without best month | Without best three | Without best quarter | Through 2019 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Daily with cash | −14.02 | 14/36 | −18.37 | −24.27 | −15.88 | −6.70 |
| Original | Daily long or short | −11.67 | 10/36 | −13.20 | −15.16 | −12.28 | −4.74 |
| Original | Separated with cash | −7.19 | 12/36 | −19.06 | −29.46 | −16.88 | −4.56 |
| Original | Separated long or short | +13.64 | 12/36 | −1.16 | −11.16 | −0.80 | +2.71 |
| Additional | Daily with cash | −2.28 | 15/36 | −5.59 | −9.45 | −6.35 | −2.77 |
| Additional | Daily long or short | −1.12 | 14/36 | −3.75 | −6.08 | −4.37 | −2.19 |
| Additional | Separated with cash | +6.29 | 16/36 | −5.68 | −12.67 | −5.72 | −3.51 |
| Additional | Separated long or short | +14.80 | 18/36 | +2.65 | −3.61 | +1.74 | +0.44 |

## Separated ridge without voluntary cash

| Panel | Seed | Full excess | Without June | Without three strongest months |
| --- | ---: | ---: | ---: | ---: |
| Original | 11 | +8.62 | −1.54 | −12.93 |
| Original | 23 | +7.14 | −6.76 | −15.61 |
| Original | 37 | +25.16 | +4.81 | −7.61 |
| Additional | 11 | +6.69 | −2.43 | −6.96 |
| Additional | 23 | +14.91 | +3.47 | −2.84 |
| Additional | 37 | +22.79 | +6.90 | −1.41 |

The average path led in 20 of 25 overlapping twelve-month windows on
the original panel and 21 of 25 on additional stocks. Adjacent windows
share eleven months. A few large moves can therefore affect many windows.
Excluding March alone raises the leads to 17.93 and 16.11 points.
The existing failure on drawdown stands.

## Interpretation and reproduction

The [method](../../docs/model-roadmap.md#monthly-concentration-of-trading-gains)
was committed at `4534d87`. Take differences between consecutive
cumulative excess observations, including zero at inception. Subtract
selected contributions while leaving all other decisions and capital
paths unchanged. Removing a month is a concentration check. Actual
retraining or resimulation without those dates would be a different
experiment.

The [diagnostic](diagnostic.json) covers 24 matched curves. All endpoints
agree with the published [daily and separated trading results](../directional-choice-2026-12-27/README.md)
and [original cash controls](../eligible-carry-2026-12-25/README.md).
The next check is whether the June advantage was concentrated in a single
session, shared across symbols and attributable to short profits or avoided
long losses. No new training, later data, selection, Colab use or staging.
