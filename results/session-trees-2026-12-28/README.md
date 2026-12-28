# Shallow trees for one-session loss risk · December 28, 2026

**One seed passed. The study failed.** Trees reduced mean squared
probability error by 10.75% against the full logistic model and 7.38%
against historical frequencies. The 0.9808% improvement over trees
using volatility alone fell below the registered 1% minimum. The rule
also required at least two passing seeds. Keep sizing disabled.

## Matching the earlier study

The [protocol](../../configs/experiments/session_trees.json) was
committed at `7be670d` before training. Restore the same 19,110 pairs of
short and long outcomes from 22 stocks and four ETFs. Score the probability
of losing at least 2% net from next open to following open. The last
entry was December 1, 2020. Annual expanding folds, preprocessing,
20-date draws, transaction costs and labels match the [logistic study](../session-risk-2026-12-27/README.md).
Each side averaged 16 depth-limited trees. See the
[method](../../docs/downside-risk.md#shallow-tree-probability-study)
and [all annual errors and seed checks](evaluation.json). Lower is better.

| Seed | Historical | Full logistic | Volatility trees | Full trees | Passed |
| --- | ---: | ---: | ---: | ---: | --- |
| 11 | 0.081822 | 0.084593 | 0.076499 | 0.075674 | Yes |
| 23 | 0.081822 | 0.084908 | 0.076507 | 0.075948 | No |
| 37 | 0.081822 | 0.085228 | 0.076592 | 0.075724 | No |
| Mean | 0.081822 | 0.084910 | 0.076533 | 0.075782 | No |

Seed 23 improved 0.73% versus volatility alone and its long forecast
worsened. Seeds 23 and 37 beat logistic regression only in 2020.
The mean gains against each reference remained positive after excluding
all outcomes touching March 2020 or any single session.

| Year | Historical | Full logistic | Volatility trees | Full trees |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 0.067059 | 0.064222 | 0.064698 | 0.064211 |
| 2019 | 0.040201 | 0.039458 | 0.040245 | 0.039719 |
| 2020 through December 1 | 0.143001 | 0.156661 | 0.128753 | 0.127473 |

## What remains weak

Compared with volatility alone, adding the other inputs reduced short
error by 1.73% and long error by just 0.21%. March entries and exits
showed the largest gap for longs. The full tree model predicted 19.67%
risk versus 34.95% observed on longs, and 25.81% versus 27.59% on shorts.
The average for both sides was 22.74% versus 31.27%. The earlier logistic
model predicted 58.67%. See [both models' probability bands](calibration.json)
for the two tree variants. The earlier study retains its own
[calibration report](../session-risk-2026-12-27/calibration.json).

Check whether the risk changes are shared across stocks and whether
recent, already released loss frequencies contain information beyond
the static annual reference. Keep the model and thresholds frozen.
These were final probability fits only. No checkpoint selection, trade,
account return, drawdown, short P&L or new holding comparison. The
[trading gate](../directional-choice-2026-12-27/README.md) remains
closed. No development or retired-test access.

## Verification and cleanup

Colab CPU `rl-stocks-cpu-4c425366146f` ran Python 3.13.18 at 0.08 units
per hour. Estimated usage was 0.009668 units. The displayed debit was
0.00 and the project ledger reached 42.376963 units. Owned shutdown
was verified and Colab reported zero assignments and 199.75 units.
Retained all 18 verified exports and the final archive. Scoring
reproduced exactly after [cleanup](cleanup.json) removed the verified
upload and a duplicate checkpoint of 11 exports, totaling 19,176,567
bytes. Removed the temporary checkout. Independent replay of the old
logistic control matched every field except the updated evaluator source
hash. Its 11,124-byte temporary copy was removed.

## Shared stock losses · December 28, 2026

Among the 22 original stocks, long trades lost at least 2% in 8.92%
of cases. Given a loss on one stock, a distinct stock also lost at
least 2% on the same trade dates 38.99% of the time. For shorts the
rates were 9.58% and 30.75%. During trades touching March 2020, the
two long rates rose to 35.38% and 74.12%. These are same-date outcomes.
They would have been unknown when placing the trades.

A strictly lagged rate from the last 20 released stock panels improved
on the annual historical reference overall. It lagged both tree models
in every year for each direction. Lower scores are better.

| Stocks only | Annual frequency | Recent frequency | Volatility trees | Full trees |
| --- | ---: | ---: | ---: | ---: |
| Long, all 735 dates | 0.082793 | 0.079934 | 0.077935 | 0.077810 |
| Short, all 735 dates | 0.088334 | 0.084486 | 0.082238 | 0.081046 |
| Long, 23 dates touching March | 0.320421 | 0.254538 | 0.251724 | 0.250720 |
| Short, 23 dates touching March | 0.242414 | 0.215087 | 0.205877 | 0.197084 |
| Long, other dates | 0.075117 | 0.074294 | 0.072321 | 0.072225 |
| Short, other dates | 0.083357 | 0.080267 | 0.078244 | 0.077298 |

The recent rate beat annual frequencies in 2018 and 2020 and fell
behind in 2019. Most long losses involving a majority of stocks
occurred in 2020, accounting for 24 of 29 such dates. That year also
accounted for 15 of 22 majority-loss dates on shorts. For the full
trees, common date errors made up about 66% of long Brier loss on
March trades. There is substantial shared variation, but the simple
recent rate alone offered no forecasting advantage over the trees.

[All years, seeds and error components](shared-risk.json) reproduced
twice. Date and within-date errors reconcile to the pooled loss. See
the [method](../../docs/downside-risk.md#shared-stock-losses) committed
at `250a5eb`. These are the same frozen annual models and periods.
No new fits, trades, changes to the failed gate, charges or staging.

## Inherited position audit · December 28, 2026

**The starting-position assumption explains little of the March risk
gap.** For the separated policy, the 2% loss rate over trades touching
March was 34.89% from cash and 34.95% on the continuous account. Across
all dates, the flat label and the continuous mark disagreed in 418 of
57,330 windows (0.73%). Of 4,473 marked losses, 65 were absent from
the flat labels. Another 353 flat losses did not occur on the actual
path. These events are pooled across the same three seeds.

Each row uses the requested side, even if protection subsequently
prevented the request. The middle rate starts with actual holdings and
liquidates at the next open. The continuous rate values the account
before opening fills, leaving those fills for the next interval.

| Policy and group | Windows | From cash | Inherited with liquidation | Continuous mark |
| --- | ---: | ---: | ---: | ---: |
| Daily, all | 57,330 | 8.57% | 8.29% | 8.11% |
| Separated, all | 57,330 | 8.30% | 7.99% | 7.80% |
| Separated, stocks | 48,510 | 8.65% | 8.35% | 8.14% |
| Separated, ETFs | 8,820 | 6.43% | 5.99% | 5.94% |
| Separated, long requests | 55,305 | 8.38% | 8.05% | 7.86% |
| Separated, short requests | 2,025 | 6.37% | 6.37% | 6.12% |
| Separated, March overlap | 1,794 | 34.89% | 34.95% | 34.95% |
| Separated, other dates | 55,536 | 7.45% | 7.12% | 6.93% |

On the separated policy, the full trees' Brier error was 0.068812
against continuous marks versus 0.068839 for volatility alone. On
stocks alone the full model was slightly worse, 0.071641 versus
0.071625. Predicting the two hypothetical directions and forecasting
losses on the requested side are distinct tasks. These differences
do not qualify the forecasts or reopen the trading decision.

[Method](../../docs/downside-risk.md#risk-on-inherited-positions)
committed at `7d1c660`. [All six paths and event counts](inherited-risk.json)
reproduced twice with exact policy, holding, event and opening balance
checks. No change to positions, fit, cost model or retired-test isolation.
No additional units or redundant staging.
