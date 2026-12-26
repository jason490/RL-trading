# Forecasting one or ten sessions ahead · December 26, 2026

**Close this comparison.** Predicting a ten-session payoff reduced squared
error against its historical mean forecast in every year and seed. The
model requested long on every decision and exactly reproduced the
always-long simulation. All three seeds failed the economic requirements.

![Cumulative net returns and the paired difference across seeds](returns.png)

## Matched results

Cumulative net returns from January 2, 2018 through December 2, 2020.
Each instrument starts with $100,000 in its own account. Overall returns
weight all 26 accounts equally. Stock and ETF columns average 22 stocks
and SPY, QQQ, IWM and DIA separately. Median excess compares each stock
with holding it in percentage points. Drawdown averages the maximum
drawdowns of the individual accounts. Costs are mean dollars per account.
Mean rows average the seed statistics.

| Forecast and seed | Overall | Stocks | ETFs | Median stock excess (pp) | Drawdown | Costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hold | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| One 11 | 43.86% | 45.75% | 33.50% | +0.57 | −36.11% | $2,420 | 11/22 |
| One 23 | 42.97% | 43.69% | 39.04% | −8.12 | −35.06% | $2,256 | 10/22 |
| One 37 | 45.59% | 46.30% | 41.68% | −3.08 | −36.76% | $2,488 | 10/22 |
| One mean | 44.14% | 45.25% | 38.07% | −3.54 | −35.98% | $2,388 | — |
| Ten 11 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ten 23 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ten 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ten mean | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | — |

The always-long curve coincides with the ten-session curve. A constant
request still incurs forced exits, protective fills, resizing and re-entry.
The 13.18-point shortfall to holding includes 10.64 points less overnight
P&L, 0.59 points more intraday P&L, 2.74 points more costs and 0.39 points
less dividend income. Rounded components may differ by 0.01 point.

## Forecasts and trading decisions

Each forecast column below shows the percentage reduction in pooled squared
error relative to the past mean payoff at the same horizon. Net differences
compare ten with one session. The last column subtracts the single largest
paired daily contribution without changing trades.

| Seed | One | Ten | Net difference (pp) | Excluding best date (pp) |
| --- | ---: | ---: | ---: | ---: |
| 11 | −0.026% | 1.424% | −0.58 | −2.53 |
| 23 | −0.012% | 1.607% | +0.30 | −1.34 |
| 37 | +0.052% | 1.830% | −2.31 | −3.25 |
| Across seeds | +0.005% | 1.620% | −0.86 | −2.06 |

The mean gain was positive for 7 of 26 instruments and 18 of 36 months.
The strongest day was September 9, 2020. Ten-session forecasts ranked
stocks inconsistently. Average daily rank correlations for predicted and
realized long minus short payoffs ranged from +0.065 to +0.072 in 2018,
+0.060 to +0.065 in 2019 and −0.069 to −0.060 in 2020.

Each [request sequence](requests.json) starts long. A switch requires
an advantage greater than six basis points plus the paired bootstrap
standard deviation. Across seeds the ten-session mean forecasts ranked
long first on 57,093 of 57,408 decisions. Cash led on 304 and shorts on
11. None of those 315 alternatives cleared the switch requirement.
The one-session policy switched 97, 105 and 61 times. It requested shorts
87, 53 and 31 times with contributions of +0.67, −0.40 and −0.16 points.
The ten-session policy earned zero from shorts. No seed in either arm
earned positive total and short returns on either declining stock.
Decliners are used only for reporting.

## Scope and verification

The [protocol](../../configs/experiments/holding_horizon.json) fixed
seven price inputs, both horizons, all three seeds, the trading rule
and criteria before training. The annual walk-forward fits shared the
same eligible rows, scaling and block samples. Purging to the longer
label also changes the one-session training set compared with the
[previous study](../peer-payoffs-2026-12-26/README.md).

| Year | Eligible past examples | Decisions per seed | Mature outcomes |
| --- | ---: | ---: | ---: |
| 2018 | 45,500 | 6,526 | 6,526 |
| 2019 | 52,026 | 6,552 | 6,552 |
| 2020 | 58,578 | 6,058 | 5,798 |

The last ten sessions count only toward trading performance. This is
reused training history with retrospective membership and overlapping
targets. No development or retired-test evaluation, checkpoint selection,
sentiment features or promotion occurred. No thresholds were retuned.

The [evaluation](evaluation.json) records hashes, all monthly curves,
annual scores, decisions, attribution and gates. The Colab CPU kernel
ran Python 3.13.18 at revision `a4a2d518`. Nine 16-member ensembles
restored 229,632 scalar forecasts within 1e−12 and 344,448 decisions
exactly across both horizons and three possible prior requests. Two
[offline replays](../../docs/holding-horizon.md#replaying-the-completed-study)
agreed. All three ten-session account path digests equal the control.

Session `rl-stocks-cpu-331e8d89028a` was verified stopped. The account
decreased 0.01 units against 0.004559 estimated. The ledger charged 0.01,
reaching 42.347074 cumulative units. Colab showed 199.75 units and no
active sessions. [Cleanup](cleanup.json) verified 919 upload members
and removed the 16,453,852-byte duplicate. The datasets, nine ensembles,
archive, receipts and ledger remain local. Temporary checkout removed.

## What improved in the forecasts

The [error audit](errors.json) restored all nine ensembles and reconciled
18 annual model error totals and their historical references. It reused
the 18,876 mature observations per seed and horizon. No fit, new trading
path, threshold change or Colab allocation occurred.

Positive percentages indicate lower squared error than the corresponding
historical mean forecast. Pool losses before calculating ratios. The
directional component compares long and short payoffs. Its shared part
measures errors in the daily average across instruments. The remainder
measures errors in differences among instruments on the same date.

| Horizon and group | Short | Long | Direction | Shared direction | Within date |
| --- | ---: | ---: | ---: | ---: | ---: |
| One session, all | −0.18% | +0.18% | −0.01% | −0.17% | +0.15% |
| Ten sessions, all | +1.24% | +1.99% | +1.67% | +3.01% | −0.12% |
| Ten sessions, stocks | +1.05% | +1.96% | +1.57% | +3.01% | −0.10% |
| Ten sessions, ETFs | +2.69% | +2.24% | +2.49% | +2.73% | −0.12% |

The ten-session shared direction improved by 1.10%, 3.24% and 3.44%
in 2018, 2019 and 2020. Within-date improvements were +0.27%, +0.75%
and −0.74%. Shared directional gains accounted for 104.65% of the net
squared error saved. The other components erased some of this gain.
Lower errors alone did not change the strategy's requests. A separate
experiment can test direct prediction of the average payoff across all
accounts, using each trading date as one observation.

Reproduce with
`PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.horizon_errors`.
