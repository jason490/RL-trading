# Stock breadth and downside risk · December 28, 2026

**Closed with zero passing seeds.** Adding the 22 stocks' latest mean
return, return dispersion, fraction declining and average volatility
to individual volatility reduced Brier error by 0.0304%. The registered
minimum was 1%. Error was 0.96% higher than for the [previous full
trees](../session-trees-2026-12-28/README.md). Neither model qualifies
for position sizing.

## Matched probabilities

Each estimate covers a net loss of at least 2% from the next open to
the following open. Score both directions on 19,110 symbol dates across
22 stocks and four ETFs. ETFs do not enter the four panel features.
Entries span January 2, 2018 to December 1, 2020. Each fit uses only
labels released before the year's first decision. All 18 earlier
tree exports matched the new sample identities, labels and forecast
dates. Lower scores indicate smaller squared probability errors.

| Seed | Historical | Volatility trees | Previous full trees | Breadth trees |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.081822 | 0.076499 | 0.075674 | 0.076691 |
| 23 | 0.081822 | 0.076507 | 0.075948 | 0.076495 |
| 37 | 0.081822 | 0.076592 | 0.075724 | 0.076343 |
| Mean | 0.081822 | 0.076533 | 0.075782 | 0.076510 |

| Year | Historical | Volatility trees | Previous full trees | Breadth trees |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 0.067059 | 0.064698 | 0.064211 | 0.064130 |
| 2019 | 0.040201 | 0.040245 | 0.039719 | 0.040208 |
| 2020 through December 1 | 0.143001 | 0.128753 | 0.127473 | 0.129334 |

Compared with volatility alone the long-side error improved by 0.43%
and short-side error worsened by 0.36%. Removing the contributions of
trades touching March 2, 2020 reversed the pooled advantage. Against
annual historical rates, the gain was 6.49%. This result gives little
support for using the four panel features to size trades. It cannot
settle whether other cross-stock information would help on fresh dates.

## Verification

[Protocol](../../configs/experiments/breadth_risk.json) and
[method](../../docs/downside-risk.md#cross-stock-breadth) committed
at `597caf7` before training. The [evaluation](evaluation.json) reproduced
exactly after cleanup. Only final fits were used. No checkpoint selection,
account returns, drawdown, short P&L, later data or trading changes.
The [previous trading result](../directional-choice-2026-12-27/README.md)
remains the latest matched account comparison.

Colab CPU `rl-stocks-cpu-6ada77e3bf7c` ran on Python 3.13.18 at 0.08
units per hour. Estimated usage was 0.005195 units with a displayed
debit of 0.00. The cumulative ledger reached 42.382158 units. Colab
confirmed owned shutdown, zero active assignments and 199.75 units
remaining. [Cleanup](cleanup.json) removed 18,429,556 bytes of verified
upload staging. Retained all nine model exports and the final archive.
Removed the temporary checkout.
