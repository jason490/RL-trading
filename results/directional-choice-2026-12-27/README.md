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
