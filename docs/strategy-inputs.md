# Strategy measurements as model inputs

A learned predictor can use the values a strategy computes before it
chooses a trade. Keep the strategy's entry orders, sizing, future exits
and realized P&L outside the input. The simulator continues to apply
common execution costs and protections. The research code has no runtime
dependency on a separate strategy repository.

| Strategy | Candidate measurements | Current support |
| --- | --- | --- |
| EMA/SMI | Distance from both moving averages, crossover direction and smoothed momentum | [Tested on three seeds](../results/ema-smi-2026-12-27/README.md), failed the joint gate |
| SwingTrend | Confirmed trend, sideways state, time since confirmation, distance to confirmed swing levels | [Tested on three seeds](../results/swingtrend-2026-12-27/README.md), failed the joint gate |
| Noise Band Breakout | Price relative to upper and lower bands, VWAP distance, time-of-day volatility | Requires completed five-minute bars and matched historical time slots |
| Noise Band V2 | Changes in band width and distances from its variant boundaries | Check overlap with the first version before any second study |
| Zarattini Beat the Market | Intraday breakout, noise, VWAP distance, realized volatility and availability | Existing [SPY feature experiment](../results/direction-classifiers-2026-12-22/README.md) reduced returns for both classifiers |

## Daily EMA/SMI

Call `augmented_daily(bars)` from
[`rl_stocks.features.momentum.ema_smi`](../src/rl_stocks/features/momentum/ema_smi.py)
with a single chronological series of completed daily bars. Use the same
source history and warmup for both comparison arms. The helper returns
the standard daily rows and feature names with six additional columns.
It leaves the default seven-column schema and all saved models intact.

1. Divide the mean of open, high, low and close by the 7-session and
   13-session closing-price EMAs, subtracting one from each ratio.
2. Record +1 when the fast EMA crosses above the slow EMA and −1 on the
   opposite crossover. Zero means neither event. This describes a past
   change in relative prices. It never sets the position.
3. Over 35 bars, compute close minus the midpoint of the highest high
   and lowest low. Smooth that difference and the high-low range
   separately, each with two successive 30-session EMAs. Twice the first
   series divided by the second gives SMI on a fractional scale.
4. Include a 9-session EMA of fractional SMI. Set both values to zero
   with a cleared readiness flag when the range is undefined or negligible.
   Otherwise the flag is one.

All EMAs start from the first available value. Split factors enter on
their effective day. Use the row's availability time as the earliest
decision cutoff. A five-minute feature observed later must wait for a
subsequent decision. Daily OHLCV cannot recover the intraday path.

## How to test incremental value

Register a fresh pair of annual fits before training. Keep the seven
daily inputs as the control and add only the six EMA/SMI fields to the
candidate. Use the same dates, seeds, label releases, model, trading
costs, order timing, position limits and evaluation rules. Fit scaling
on each fold's eligible past. Compare net excess, breadth across stocks,
ETF outcomes, drawdown and short contributions. Do not append columns to
an existing checkpoint. The [85-stock replay](stock-transfer.md) is already
observed and cannot serve as fresh confirmation.

With the SPY intraday inputs, logistic regression fell from 50.65% to
4.32% and Extra Trees fell from 38.45% to −26.44% on reused historical
dates. These results apply to that specific feature set and training
design. The separate daily EMA/SMI comparison improved net returns over ridge
but fell short on forecasts, ETFs and stock outcomes versus holding.

### Matched input preflight

Run `python -m rl_stocks.training.supervised.momentum_data` against the
locked daily and holding-horizon datasets. The helper uses just the train
bars for the 26 fitting accounts and verifies the original seven values
and next execution timestamp per record. It appends six measurements
without changing the original release times or targets. All 64,922 rows
matched with at least 202 prior bars, including the terminal decisions
without complete labels. The resulting in-memory input digest is
`ad6eca90415752374b7066674a1a4637b54ec368cd114ab0f9065c3f4c64cccc`.
This check performs no training or trading.

## Preregistered daily comparison

The [EMA/SMI protocol](../configs/experiments/ema_smi.json) preserves the
one-session arm of the [holding horizon study](holding-horizon.md).
The original four target columns are independent ridge regressions. Only
the one-session long and short outputs set requests and enter the forecast
test. Both arms retain the longer horizon's purge for exact pairing. The
last ten dates contribute to simulated trading only. The score uses the
squared error of the long-minus-short forecast per instrument and date.
Require improvements over both the historical mean and original ridge
pooled and in two common years. Check net performance against both
unmodified ridge and always long after subtracting each strongest paired
day. Apply stock, ETF, median and drawdown gates at the seed mean and in
two of three seeds. No checkpoint selection or retired-test evaluation.

1. Build the immutable input with
   `python -m rl_stocks.training.supervised.momentum_data`.
2. From the clean committed study checkout with shared ledger, use
   `python -m rl_stocks.runtime.colab.momentum --cli-python "$CLI_PYTHON"`
   once with the existing CLI interpreter. The CPU allocation is limited
   to one hour and 0.25 units including setup and retrieval.
3. After verified shutdown and retrieval, run
   `python scripts/evaluate_momentum.py artifacts/colab/SESSION --output OUTPUT`
   with the actual session ID and a new output path. Require the nine
   reference file hashes and three original account path hashes to match.
   Keep the accepted models, archive, compact evaluation and cleanup receipt.

## Confirmed SwingTrend measurements

The [SwingTrend comparison](../configs/experiments/swingtrend.json)
uses the original seven daily inputs and adds 13 fields for the candidate
only. It excludes EMA/SMI. It uses the same dates, costs, annual fits,
label cutoffs and gates as the EMA/SMI experiment.

Install the optional local builder with
`python -m pip install --require-hashes --no-deps -r requirements-swing.lock`
in the matching Python 3.13 environment. The immutable training payload
contains numeric rows, so the Colab worker needs no swing library.
Version 2.0.4 of SwingTrend matched the strategy project's implementation
hash. Its settings use 5% retracement, 20 bars for sideways state and
a 40-bar minimum. The builder retains at least 200 prior bars.

Read trend direction, stability, sideways state, bars since swing and
completed legs immediately after each bar. Breakouts and reversals are
signed measurements on the confirmation date. For each structural level
(change of character, swing high and swing low), store close divided by
the level minus one plus a separate presence flag. Missing levels have
distance zero and flag zero. No callbacks write into past rows.

The 13 fields matched the reference strategy's indicator output on 200
synthetic bars with four breakouts and four reversals. Every synthetic
prefix reproduced the corresponding rows. Three growing historical
prefixes on each of 26 instruments also matched, with 64,922 aligned
observations and at least 202 prior bars.

Run `python -m rl_stocks.training.supervised.swing_data` to verify and
save the input. The single-use launch command is
`python -m rl_stocks.runtime.colab.swing --cli-python "$CLI_PYTHON"`.
Use a clean committed source checkout with the shared usage ledger.
After retrieval and verified shutdown, use
`python scripts/evaluate_swing.py artifacts/colab/SESSION --output OUTPUT`.
Only the original one-session control and candidate forecasts enter the
paired feature comparison. Keep the original study payload and model
identities available for verification.
