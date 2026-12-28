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

## June 11 accounted for most of the lead

June 11, 2020 was the largest June contribution in all six paths. It
accounted for 97.54% of the original panel's full-period advantage and
64.70% on the 85 additional stocks. Excluding only that day's contribution
leaves +0.34 and +5.22 points respectively. Removing the strongest
three June days leaves −4.45 and +0.93 points. These calculations keep
all other decisions and positions fixed.

| Panel | Seed | Model | Long | Short | Holding | Excess | Already short | Positive short P&L |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 11 | +6.29 | −0.72 | +7.02 | −7.50 | +13.80 | 24/26 | 24/26 |
| Original | 23 | +3.48 | −2.22 | +5.70 | −7.50 | +10.99 | 19/26 | 19/26 |
| Original | 37 | +7.62 | −0.31 | +7.93 | −7.50 | +15.13 | 25/26 | 25/26 |
| Original | Mean | +5.80 | −1.08 | +6.88 | −7.50 | +13.30 | 68/78 | 68/78 |
| Additional | 11 | +3.84 | −1.35 | +5.19 | −6.22 | +10.06 | 66/85 | 65/85 |
| Additional | 23 | +1.66 | −2.38 | +4.03 | −6.22 | +7.88 | 50/85 | 49/85 |
| Additional | 37 | +4.56 | −1.15 | +5.71 | −6.22 | +10.78 | 68/85 | 67/85 |
| Additional | Mean | +3.35 | −1.63 | +4.98 | −6.22 | +9.57 | 184/255 | 181/255 |

All P&L columns are June 11 changes as points of initial capital, rounded
independently. These differ from one-day returns on the prior close.
Already short counts use June 10 closing inventory. Mean rows pool
account counts over seeds. Across the whole month shorts contributed
+7.20 and +5.75 points respectively. The model did earn net short
profits, but the matching losses from holding also made the gap large.

[All June days and component totals](june.json) reproduced twice from
unchanged trading and holding histories. The [method](../../docs/model-roadmap.md#june-attribution)
was committed at `37ba4df`. Each month and selected day's components
reconcile to its matched curve. No new training, trades, allocation,
later data or staging. Check all similarly widespread short positions
before attributing this outcome to repeatable timing skill.

## How often were most accounts short?

**Nine distinct dates on the original panel and eight on the additional
stocks** followed a close with more than half of accounts short in at
least one seed. The dates fell in December 2018 and June 2020, plus
January 4, 2019 for the original group only. Several dates were consecutive.
These are very few independent opportunities to assess timing skill.

| Panel | Dates included | Distinct dates | Ahead / seed-days | Model | Holding | Excess | Short contribution |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | All qualifying | 9 | 16/22 | +11.62 | −9.36 | +20.98 | +10.61 |
| Original | Except June 11 | 8 | 13/19 | +5.82 | −1.85 | +7.67 | +3.73 |
| Original | Except June 2020 | 5 | 8/11 | +2.91 | −3.53 | +6.45 | +3.18 |
| Additional | All qualifying | 8 | 11/17 | +4.11 | −8.40 | +12.51 | +6.43 |
| Additional | Except June 11 | 7 | 8/14 | +0.76 | −2.18 | +2.94 | +1.46 |
| Additional | Except June 2020 | 4 | 5/8 | +0.25 | −3.09 | +3.34 | +1.68 |

Each seed-day counts one seed on one qualifying date. Sum contributions
as points of starting capital across the qualifying dates within each
seed, then average three seeds. Model includes the remaining long
accounts, costs and all fills. The original panel lost about 7.34 points
relative to holding across all other dates combined. Short profits
persisted in aggregate without June 11, but original seed 11 trailed by
0.88 points on the remaining qualifying dates.

[All dates, adjacent sessions and seeds](short-clusters.json) reproduced
twice using the [previous-close rule](../../docs/model-roadmap.md#majority-short-inventory)
committed at `1e3b0f8`. The three seeds reuse the same prices. These
counts do not estimate a future win probability. No new training,
later data, Colab charges, temporary staging or trading changes.
