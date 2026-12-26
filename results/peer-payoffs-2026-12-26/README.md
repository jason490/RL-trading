# Peer-relative payoff regression · December 26, 2026

**Closed with zero passing seeds.** The peer model ranked stocks slightly
better than the absolute model. Its payoff errors were higher in every
year and its mean return was 4.89 percentage points lower. Both models
trailed holding. No checkpoint search, threshold changes, development
evaluation, retired-test access or promotion occurred.

![Monthly paired returns and the range of differences across seeds](returns.png)

## Matched accounts

These are cumulative returns after modeled costs on January 2, 2018 through
December 2, 2020. Each instrument starts in a separate $100,000 account.
The four ETFs are SPY, QQQ, IWM and DIA. Drawdown averages the worst
peak-to-trough loss in each account. Median excess compares each stock
with holding that same stock, in percentage points. Mean rows average
seed statistics. The retrospective panel can introduce survivorship bias.

| Approach | Overall | 22 stocks | 4 ETFs | Median excess | Drawdown | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — |
| Always long with mandatory exits | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | 4/22 |
| Absolute 11 | 38.19% | 37.01% | 44.64% | −7.41 | −36.95% | 7/22 |
| Absolute 23 | 45.38% | 46.43% | 39.58% | −8.27 | −35.77% | 7/22 |
| Absolute 37 | 43.73% | 44.11% | 41.68% | −9.01 | −36.56% | 6/22 |
| Absolute mean | 42.43% | 42.52% | 41.97% | −8.23 | −36.43% | — |
| Peer 11 | 35.79% | 35.00% | 40.14% | −21.26 | −38.06% | 3/22 |
| Peer 23 | 38.43% | 38.11% | 40.14% | −12.55 | −40.22% | 4/22 |
| Peer 37 | 38.43% | 38.11% | 40.14% | −12.55 | −40.22% | 4/22 |
| Peer mean | 37.55% | 37.08% | 40.14% | −15.45 | −39.50% | — |

Peer trailed stock holding by 21.07 points and ETF holding by 7.00 points.
Mean maximum drawdown worsened by 3.45 points. All three exceed the
two-point tolerance. The peer model trailed always long by 5.73 points.
The absolute control reproduced all three [previous daily account
paths](../eligible-carry-2026-12-25/evaluation.json) exactly. Holding
and mandatory-exit control hashes also matched.

## Forecasts and decisions

Both arms used seven daily features and identical bootstrap samples.
The peer model centered features and training targets within stocks and
within ETFs separately on each date. Each fit restored its sampled mean
payoff in the intercept. Only inputs were centered at inference.
The [protocol](../../configs/experiments/peer_payoffs.json) fixed all
thresholds before training.

| Seed | Absolute rank | Peer rank | Peer error reduction vs absolute | Net gain vs absolute (pp) | Gain excluding strongest date (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 0.0118 | 0.0183 | −0.099% | −2.39 | −3.86 |
| 23 | 0.0116 | 0.0164 | −0.089% | −6.95 | −8.33 |
| 37 | 0.0074 | 0.0196 | −0.075% | −5.31 | −6.15 |
| Mean | 0.0103 | 0.0181 | −0.087% | −4.89 | −5.91 |

Ranks are daily Spearman correlations between predicted and actual
long-minus-short payoffs across stocks, averaged over 735 dates. Within-date
stock squared error improved 0.080% over the historical action means,
but increased relative to absolute forecasts in all nine year and seed
comparisons. Neither the predictive nor economic criteria passed. The
largest mean paired contribution was +1.03 points on February 4, 2020.
Excluding it subtracts that day's contribution on the observed paths.
No fills were changed and no date was removed from training or scoring.

The [request audit](requests.json) tracks the previous request, the highest
mean predicted payoff and the next request. Cash had a zero forecast.
A change required a payoff advantage greater than six basis points plus
one paired bootstrap standard deviation.

| Peer seed | Short ranked first | Cash ranked first | Long ranked first | Changes | Cash requested | Long requested |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 1 | 7,467 | 11,668 | 5 | 920 | 18,216 |
| 23 | 0 | 7,799 | 11,337 | 2 | 360 | 18,776 |
| 37 | 0 | 9,049 | 10,087 | 2 | 360 | 18,776 |

The model started long on every symbol. Its nine changes across 57,408
decisions all went from long to cash. It retained a long request in
23,357 of the 24,315 cases where cash ranked first. Seeds 23 and 37
produced identical trading paths despite different forecasts. Mandatory
exits and position adjustments can still produce fills when a request
stays the same. Mean costs were $2,671 per peer account versus $2,363
for absolute. Mean intraday excess over holding fell from +8.25 to +1.87
points, while overnight excess improved from −18.77 to −17.55 points.

The control requested shorts 102, 33 and 29 times, contributing −1.44,
−0.10 and −0.17 points respectively. The peer model never requested a
short. CVX returned −10.21% and XOM −51.88% in every peer seed.
Neither model achieved both positive returns and profitable shorts on
either declining stock. These two ex-post labels were used only for reporting.

## Execution and retention

The [interrupted attempt](interruption.json) lost its controller before
model retrieval on December 25. Its exact shutdown time is unknown.
The account balance fell by 0.23 units across the monitoring gap. The
ledger charged 1.923252 estimated units through the December 26 idle
check. The first claim, charge and failure remain recorded. The 16,450,687
duplicate upload bytes were verified against the retained input and Git
revision before removal.

The [reviewed recovery](../../docs/peer-payoffs.md) ran the unchanged
study from revision `86d9110` in Colab CPU session
`rl-stocks-cpu-22b74c153248` with Python 3.13.18. All 18 ensembles of
16 fits restored. Annual fits used 45,734, 52,260 and 58,812 previously
available labels respectively. Each arm and seed had 19,136 decisions,
19,110 with completed outcomes. The last 26 contribute only to economic
results. All 459,264 scalar forecasts agreed within 1e−12 and all 344,448
possible prior-direction requests matched. Two [offline evaluations](evaluation.json)
agreed, including daily contributions, account digests and monthly returns.

The recovery used 0.004446 estimated units and 0.00 measured at display
precision. Cumulative ledger usage reached 42.337074. Colab showed
199.76 units remaining and no active sessions. [Verified cleanup](cleanup.json)
removed 16,452,172 duplicate upload bytes. The temporary checkout and
chart preview were removed. The original data, archive, models, verified
replay and ledger remain local.

## Requests after mandatory exits

The [inventory audit](inventory.json) compared previous requests with actual
closing inventory on the original paths. It excluded the first entry and
paired every subsequent decision with the prior session's last fill.
A reentry requires an observed fill from flat in the same direction as
the previous request.

| Model | After mandatory exits | Same-side reentries | Cash ranked first at reentry | Flat prior would request cash |
| --- | ---: | ---: | ---: | ---: |
| Absolute 11 | 839 | 834 | 331 | 733 |
| Absolute 23 | 769 | 765 | 296 | 673 |
| Absolute 37 | 893 | 892 | 375 | 821 |
| Peer 11 | 974 | 974 | 359 | 963 |
| Peer 23 | 1,003 | 1,003 | 385 | 997 |
| Peer 37 | 1,003 | 1,003 | 454 | 995 |

The peer model reopened on every one of 2,980 occasions, including 481
following stops. In 2,955 cases the saved decision for a flat account
would have requested cash under the original margin and uncertainty rule.
Those entries incurred $1,286 in fees and impact per account on average.
That figure is only 1.29 points of starting capital. It cannot explain
the entire gap and does not predict how much an alternative policy would
earn. Later fills and capital would change too.

Two local runs reproduced all six account digests. No fitting, external
sessions or new data were needed. The audit stores counts and checksums
only and created no redundant staging files.

## Closing inventory replay

**Both variants failed in all three seeds.** A [separate fixed protocol](../../configs/experiments/inventory_replay.json)
retained the same first request and all previously trained forecasts. For
each later decision it used the sign of shares actually held at the previous
close as the prior direction. Each next-open trade faced the original
protections, costs, whole-share sizing and holding limit. All six original
account paths reproduced exactly before comparison.

![Inventory-based decisions compared with holding and original peer requests](inventory-returns.png)

| Closing inventory variant | Overall | 22 stocks | 4 ETFs | Median excess (pp) | Drawdown | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Absolute 11 | 20.79% | 21.51% | 16.80% | −36.79 | −34.62% | $766 | 6/22 |
| Absolute 23 | 20.99% | 22.69% | 11.63% | −28.77 | −32.11% | $614 | 3/22 |
| Absolute 37 | 22.72% | 25.17% | 9.25% | −33.69 | −29.48% | $503 | 5/22 |
| Absolute mean | 21.50% | 23.12% | 12.56% | −33.08 | −32.07% | $628 | — |
| Peer 11 | 6.91% | 7.12% | 5.78% | −33.33 | −10.81% | $165 | 3/22 |
| Peer 23 | 4.38% | 4.13% | 5.78% | −46.65 | −9.41% | $121 | 3/22 |
| Peer 37 | 7.26% | 7.53% | 5.78% | −43.78 | −7.71% | $120 | 2/22 |
| Peer mean | 6.18% | 6.26% | 5.78% | −41.25 | −9.31% | $135 | — |

The [paired replay](inventory-replay.json) used the same holding accounts
as above. Mean net return fell 20.94 points for absolute and 31.36 points
for peer. Subtracting the best paired day increased the deficits to
25.18 and 41.50 points respectively. Peer requested cash 94.78% of the
time and absolute 77.27%. The peer drawdown improved, but the overnight
return deficit to holding grew from 17.55 to 45.45 points.

Average modeled costs fell $1,735 per absolute account and $2,535 per
peer account. The savings were insufficient to offset missed returns.
Only absolute seed 11 requested shorts, 48 times, with a −0.90-point
contribution. Neither variant achieved positive net returns and positive
short contributions on either declining stock in any seed.

This isolates a problem with the switching rule. After a forced exit,
reusing the last request often led to immediate reentry. Using inventory
instead allowed the same decision margin to keep the account flat for
long periods. The outcome does not establish a better threshold. No
change was applied to the original models. The comparison uses only
the training window. No additional Colab time, training, development
or retired-test access was needed.

Two independent executions produced identical results. All 42 focused
tests passed, including the gap-timing and best-day checks. The chart
preview was removed after inspection. The saved report contains monthly
curves and aggregate results without duplicate model files.

## Entry cost comparison

**Neither model passed.** Removing the fixed six-basis-point hurdle for
entry from cash improved every seed relative to the closing inventory
replay. It failed to recover the original mean returns or match holding.
The [fixed comparison](../../configs/experiments/flat_entry_replay.json)
retained actual fees, impact, borrow and the paired uncertainty requirement.
All invested decisions retained the original margin. No thresholds were
searched and neither change was applied to the original models.

![Entry comparison and paired gains against closing inventory](flat-entry.png)

| Model | Overall | 22 stocks | 4 ETFs | Median stock excess (pp) | Drawdown | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Absolute 11 | 34.94% | 34.05% | 39.87% | −16.94 | −37.01% | $1,823 | 8/22 |
| Absolute 23 | 34.40% | 33.46% | 39.60% | −15.26 | −37.05% | $1,615 | 4/22 |
| Absolute 37 | 36.36% | 34.92% | 44.27% | −13.46 | −35.34% | $1,552 | 8/22 |
| Absolute mean | 35.24% | 34.14% | 41.25% | −15.22 | −36.47% | $1,663 | — |
| Peer 11 | 35.72% | 35.26% | 38.26% | −13.85 | −29.22% | $1,475 | 6/22 |
| Peer 23 | 24.73% | 26.32% | 16.03% | −23.08 | −36.15% | $1,393 | 5/22 |
| Peer 37 | 41.47% | 42.76% | 34.39% | −9.37 | −26.41% | $1,272 | 8/22 |
| Peer mean | 33.97% | 34.78% | 29.56% | −15.44 | −30.59% | $1,380 | — |

The [full results](flat-entry.json) use the same 26 training accounts,
dates and costs as above. Absolute improved by 13.74 points and peer by
27.79 points versus the inventory controls. Gains stayed positive after
subtracting each comparison's most favorable date, at 11.48 and 23.58
points respectively. Both trailed the original prior-request models by
7.20 and 3.57 points and always long by 8.04 and 9.30 points respectively.

### What the six basis points did

Every simulated target starts flat and liquidates by the next open after
entry. Reconstructing 19,110 scored scenarios for each side reproduced
every target exactly. Mean costs in basis points of starting capital include
unfilled scenarios.

| Side | Fees | Impact | Borrow | Total | No fill |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long | 1.99 | 3.98 | 0.00 | 5.98 | 1 |
| Short | 1.98 | 3.96 | 1.18 | 7.13 | 100 |

The fixed hurdle therefore demanded approximately another round trip of
forecast advantage before opening from cash. The simulator charged fees
once per fill. Removing the hurdle had no effect on actual per-fill charges.

| Original flat decisions across seeds | Absolute | Peer |
| --- | ---: | ---: |
| No positive mean forecast | 24,834 | 23,579 |
| Positive mean below or equal to uncertainty | 10,548 | 24,259 |
| Blocked only by six-basis-point hurdle | 8,953 | 6,576 |
| Entry requested | 652 | 81 |
| Total | 44,987 | 54,495 |

The fixed margin alone prevented entries at 19.90% of observed flat
decisions for absolute and 12.07% for peer. It changed no direction
among already qualifying entries. These counts describe the original
paths. The new paths depend on prior fills, positions and changed equity.

Absolute requested shorts 100, 20 and 16 times for contributions of
−1.35, −0.05 and −0.12 points. Peer never requested a short. Neither
model achieved positive total returns and profitable shorts on either
declining stock in any seed. Future declines remained reporting-only.

Two independent offline executions produced identical results. The checks
restored all 18 ensembles, reproduced every original inventory path and
verified the matched holding and always-long controls. All 93 focused tests
passed. Only the compact results and chart were added. The temporary chart
preview was removed. No new model fit, Colab allocation, development
evaluation or retired-test access occurred.
