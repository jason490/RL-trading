# What happens without voluntary cash? · December 27, 2026

**Separated ridge returned 70.09% versus 56.45% for holding, but failed
the drawdown limit in all three seeds.** The daily model also failed.
The [registered comparison](../../configs/experiments/directional_choice.json)
is closed. The original forecasts and their failed predictive tests stand.

![Monthly cumulative performance of both frozen models](returns.png)

## Matched outcomes

We replayed 22 stocks and SPY, QQQ, IWM and DIA as separate $100,000 accounts
from January 2, 2018 through December 2, 2020. Returns include costs.
Only discretionary cash was removed. The model could still be flat after
a protective or mandatory exit. Drawdown averages the maximum decline of
each account. The median column reports stock excess in points.

| Requests | Net | Stocks | ETFs | Median | Drawdown | Costs per account | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Daily with cash, mean | 42.43% | 42.52% | 41.97% | −8.23 | −36.43% | $2,363 | — |
| Daily 11 | 45.74% | 46.76% | 40.14% | −8.31 | −40.05% | $2,921 | 7/22 |
| Daily 23 | 43.48% | 44.09% | 40.14% | −11.29 | −40.30% | $2,870 | 5/22 |
| Daily 37 | 45.14% | 46.05% | 40.14% | −10.95 | −40.52% | $2,815 | 5/22 |
| Daily mean | 44.79% | 45.63% | 40.14% | −10.18 | −40.29% | $2,869 | — |
| Separated with cash, mean | 49.26% | 49.26% | 49.24% | −9.00 | −35.33% | $2,409 | — |
| Separated 11 | 65.07% | 66.45% | 57.47% | +5.48 | −38.41% | $3,764 | 13/22 |
| Separated 23 | 63.60% | 64.88% | 56.56% | +2.07 | −38.72% | $3,678 | 11/22 |
| Separated 37 | 81.62% | 82.40% | 77.33% | +21.25 | −38.68% | $4,028 | 19/22 |
| Separated mean | 70.09% | 71.24% | 63.79% | +9.60 | −38.61% | $3,823 | — |

The [matched daily control](../eligible-carry-2026-12-25/README.md)
uses the same annual fit schedule as separated ridge. The later indicator
studies used different saved fits. Each predictor here has a single final
fit per year and seed. No checkpoint was selected.

## What changed

Removing voluntary cash raised average separated returns by 20.84 points.
Overnight participation contributed +12.73 points, intraday moves and
fills +7.09, dividends +2.43 and costs −1.41. Even after excluding the
strongest paired day's contribution, the advantage was 18.65 points
over the original and 13.80 over always long. Those sensitivities hold
subsequent fills fixed. All seeds lagged holding during 2019.

Separated ridge requested long 96.47% of the time. Shorts contributed
+9.37 points on average. All seeds earned positive short P&L on both
declining stocks. Only CVX finished positive overall. XOM still lost
31.10% to 35.39%. The daily model gained 0.17 points from shorts on
average and met both conditions on neither stock. These are ex-post
diagnostics. The mean drawdown penalties of 2.56 and 4.24 points for
separated and daily exceeded the fixed 2-point limit.

## Audit trail

[Method](../../docs/model-roadmap.md#follow-up-on-missed-overnight-moves)
committed at `5294432`. [All seeds, monthly curves and checksums](evaluation.json)
reproduced twice. Six original paths, always long, matched holding
and 18 frozen annual exports verified. No fit, later data, Colab charge,
temporary staging or promotion. Reused dates and a retrospectively
chosen universe limit inference. Keep the gates fixed.

## Transfer to 85 additional stocks

**Separated ridge with only long and short requests earned 44.94% against
30.14% for holding.** It beat holding on 61 of 85 stocks after averaging
the three seeds per stock. The cumulative advantage was only 0.44 points
at the end of 2019. It reached 14.80 by December 2, 2020. This concentration
in one period limits what we can conclude about new dates.

![Monthly returns on the 85 additional stocks](transfer.png)

Each row uses 85 separate accounts and the same dates, opening capital
and cost assumptions as above. The median for this table is calculated
after averaging the three returns per stock. The last column counts stocks
with positive total and positive short returns among 24 declining stocks.

| Model | Net | Drawdown | Median excess | Profitable | Beat holding | Ahead in all seeds | Decliners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 30.14% | −43.10% | 0.00 | 61 | — | — | — |
| Daily with cash | 27.86% | −43.37% | −2.25 | 61 | 36 | 23 | 3 |
| Daily long or short | 29.02% | −45.35% | −2.25 | 61 | 34 | 20 | 4 |
| Separated with cash | 36.43% | −42.43% | +10.02 | 70 | 51 | 32 | 13 |
| Separated long or short | 44.94% | −45.07% | +12.51 | 67 | 61 | 40 | 8 |

| Model | Seed | Net | Drawdown | Stocks ahead | Mean costs | Short contribution | Decliners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Daily with cash | 11 | 24.71% | −44.17% | 37 | $2,359 | +1.49 | 3 |
| Daily with cash | 23 | 28.12% | −42.73% | 45 | $2,140 | +1.55 | 4 |
| Daily with cash | 37 | 30.74% | −43.21% | 38 | $2,354 | +0.66 | 1 |
| Daily long or short | 11 | 29.11% | −45.31% | 37 | $2,791 | +2.64 | 6 |
| Daily long or short | 23 | 28.26% | −45.34% | 31 | $2,786 | +2.27 | 5 |
| Daily long or short | 37 | 29.68% | −45.40% | 32 | $2,672 | +2.51 | 2 |
| Separated with cash | 11 | 29.05% | −43.33% | 44 | $2,402 | +3.87 | 8 |
| Separated with cash | 23 | 36.97% | −42.62% | 49 | $2,223 | +4.72 | 10 |
| Separated with cash | 37 | 43.27% | −41.35% | 51 | $2,482 | +7.57 | 12 |
| Separated long or short | 11 | 36.83% | −45.41% | 51 | $3,275 | +5.90 | 10 |
| Separated long or short | 23 | 45.05% | −45.23% | 56 | $3,225 | +8.71 | 9 |
| Separated long or short | 37 | 52.93% | −44.57% | 64 | $3,433 | +12.55 | 9 |

With separated ridge, removing cash raised average returns and lowered
the number of profitable stocks. Shorts earned money on 20 of 24 declining
stocks, yet losses elsewhere left only eight positive overall with positive
short P&L. The model with cash achieved both on 13 stocks. These counts
are for reporting only. Neither model can infer future declines.

[Protocol](../../docs/model-roadmap.md#transfer-check-for-both-action-sets)
committed at `1cc1927`. [All 12 cells and account statistics](transfer.json)
reproduce the original panel paths, the 85-stock holding histories and
the prior separated-with-cash results. All monthly endpoints reconciled
to the individual returns. The stocks were absent from fitting, but
the dates were reused and no independent ETFs were available. No new
fits, promotion, later data, Colab use or temporary staging.
