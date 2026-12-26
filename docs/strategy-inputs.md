# Strategy measurements as model inputs

A learned predictor can use the values a strategy computes before it
chooses a trade. Keep the strategy's entry orders, sizing, future exits
and realized P&L outside the input. The simulator continues to apply
common execution costs and protections. The research code has no runtime
dependency on a separate strategy repository.

| Strategy | Candidate measurements | Current support |
| --- | --- | --- |
| EMA/SMI | Distance from both moving averages, crossover direction and smoothed momentum | Optional daily feature builder, no trained model yet |
| SwingTrend | Confirmed trend, sideways state, time since confirmation, distance to confirmed swing levels | Proposed daily inputs. Timestamp each pivot at confirmation. Never backfill the earlier pivot date. |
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
design. No evidence yet establishes a return improvement from EMA/SMI,
SwingTrend or the noise-band variants.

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
