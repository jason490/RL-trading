# Five-session position payoff regression

**All three seeds failed.** The forest returned 45.14% on average compared
with 56.45% for holding. A 2.28 percentage point improvement in mean maximum
drawdown came with an 11.31 point return shortfall. The largest gap was in
ETFs, where the mean lagged holding by 19.15 points.

![Monthly returns for holding, the position-only control and all regression seeds](returns.png)

## Matched accounts

These are mean cumulative net returns from 26 separate $100,000 accounts
from January 2, 2018 through December 2, 2020. No portfolio rebalancing
across symbols is assumed. Drawdown is the mean of individual maximum
drawdowns. The stock median compares each stock with holding that stock.
The last column counts declining stocks where both total return and net
short P&L were positive. The declining cohort is for reporting only.

| Model | Net return | Stocks | ETFs | Median stock excess (pp) | Drawdown | Stocks ahead | Decliners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Position mean | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 | 0/2 |
| Forest 11 | 46.53% | 48.47% | 35.86% | −14.22 | −32.34% | 8/22 | 0/2 |
| Forest 23 | 47.65% | 50.47% | 32.14% | −13.66 | −32.63% | 9/22 | 0/2 |
| Forest 37 | 41.25% | 45.85% | 15.99% | −23.45 | −36.33% | 8/22 | 0/2 |
| Forest mean | 45.14% | 48.26% | 28.00% | −17.11 | −33.77% | — | — |

The position-only control estimated mean relative payoffs by the sign
of the starting inventory, using only completed training observations.
It requested long every day and reproduced the [constant long reference](../feasible-references-2026-10-31/README.md).
The forest improved on that control by 1.87 points on average, with one
losing seed relative to the control. Its average calendar-year account returns
were −3.32%, +23.64% and +18.00% through December 2 respectively. Holding
returned −0.36%, +33.45% and +15.09% over the same intervals.

## What the model learned

| Seed | Error reduction vs control | Years better | Long contribution (pp) | Short contribution (pp) | Mean costs | Cash requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | −0.88% | 0/3 | +51.45 | −4.92 | $3,824 | 835 |
| 23 | −0.92% | 0/3 | +50.44 | −2.79 | $3,903 | 789 |
| 37 | −1.01% | 0/3 | +43.32 | −2.07 | $3,579 | 983 |

Each seed made 19,136 daily requests, repeating a decision for five sessions
except for the final partial block. The forests requested long exposure
90.57% of the time, cash 4.54% and short exposure 4.89%. Neither declining
stock (CVX and XOM) produced a positive total return in any seed. Costs are
included in returns and contribution figures.

From copies of the actual accounts, a separate diagnostic compared each
chosen action with a cash request for the same five sessions. The 560
completed short blocks across seeds had a mean forecast of +15.75 basis
points relative to cash and a realized mean of −62.00 basis points. The
10,386 long blocks averaged +36.40 forecast and +22.71 realized. For the
5,689 blocks starting with a position older than five sessions the forecast
averaged +35.29 against +15.07 realized. Training scenarios only simulated
five sessions of preceding history. These are correlated observations and
do not establish why the forecasts were optimistic.

## Acceptance and reproducibility

The [protocol](../../configs/experiments/position_payoffs.json) fixed all nine
64-tree fits before training. The [method](../../docs/position-payoffs.md)
explains target generation, execution and the annual purge. Fit and forward
scenario counts were 7,722/3,978, 11,700/3,900 and 15,600/3,588. Each year
used its own training normalizer. The mean squared error was 0.94% higher
than the control, missing the required 1% reduction. The stock, ETF and
median stock excess requirements also failed. There was no checkpoint
selection, development scoring, retired-test access or promotion.

The [evaluation](evaluation.json) contains all fold errors, seed decisions,
monthly histories, stock differences, risk, short contributions and model
hashes. Colab CPU ran Python 3.13.18 from clean revision `fb13cc8`. All nine
portable models reproduced native predictions within 1e-12 and identical
directions for 34,398 forward scenarios. Two offline evaluations produced
the same complete output across 76,544 daily account steps including the
control. Each matched the original holding checksum. The historical panel
is reused and subject to survivorship bias.

## Operations and next question

A [closed connection](setup-failure.json) interrupted the first bootstrap
before any training worker ran. After verified shutdown the same scientific
protocol completed in one replacement session. Estimated charges were
0.000833 and 0.004566 units, totaling 0.005399. The balance did not change
at displayed precision. Both sessions stopped and an independent CLI check
reported 200.00 units, no assignments and zero hourly consumption. The
ledger recorded 40.392181 cumulative units.

The [cleanup inventory](cleanup.json) confirms verification of 862 members
per upload against Git and immutable inputs. Removing both redundant uploads
and the partial bootstrap log saved 20,443,076 logical bytes. The temporary
checkout was removed. The accepted archive, nine portable models, kernel
record and original claims remain under the local artifact and runtime roots.
Use `artifacts/colab/rl-stocks-cpu-8d6527a5bb21` for offline replay.

## Where the extra forecast error came from

The [saved-forecast decomposition](error-components.json) compares errors
for the same decision date, five-session starting history and requested
side. For each group of 26 instruments, the average forecast error is the
common component. Each instrument's deviation from that average is the
within-date component. The two squared-error totals add back to the saved
scores for every year and seed.

| Year | Common error change by seed 11 / 23 / 37 | Within-date error change by seed 11 / 23 / 37 |
| --- | --- | --- |
| 2018 | +5.93% / +6.43% / +5.69% | +2.60% / +2.39% / +2.43% |
| 2019 | −1.62% / −1.92% / −1.26% | +1.22% / +1.04% / +1.07% |
| 2020 | −0.39% / −0.31% / −0.05% | +0.40% / +0.55% / +0.60% |

Compared with the position-only mean, the forest increased within-date
squared error in all nine comparisons. This accounted for 67.54% of the
extra error across the full panel. Common error was 0.69% worse overall
despite improving in 2019 and 2020. A common error can include shared model
bias or trading assumptions as well as market movement.

This diagnostic used frozen outputs only. No parameters, thresholds, returns,
selection decisions or account charges changed. Close this forest family.
A separate study could test whether a model trained to estimate downside
risk can recognize large losses before trading. Use a fixed risk target,
compare with a causal volatility baseline and require economic improvement
after costs before opening development evaluation.
