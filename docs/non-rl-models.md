# Models outside reinforcement learning

The daily RL agents jointly learn direction, exposure and three protective
parameters. This makes it hard to tell whether a poor return comes from the
forecast, sizing or the exits. In the [saved comparison](../results/recurrent-offpolicy-fit-2026-10-31/README.md),
the final SAC model did better on the fitted period and worse on development
than its earlier checkpoint. That pattern is consistent with overfitting.
The changing market period and execution choices also matter. Even a
[constant long request](../results/feasible-references-2026-10-31/README.md)
lagged passive holding by 13.17 percentage points on the fitted period.

## Separate predictors from execution

Use `src/rl_stocks/models/` for statistical and supervised predictors. Existing
RL policies stay in `rl/`. Keep data, execution, directional accounting and
reports shared. The [fixed diagnostic](../configs/experiments/zarattini_regime.json)
compares three predictors with no fitted weights, seeds or checkpoint selection.

| Model | Information at the daily decision |
| --- | --- |
| Time-series momentum | Compare split-adjusted closes 252 sessions apart, mathematically equivalent to the sign of cumulative log return with exact zero on ties |
| Gaussian hidden Markov filter | Forward probability of an up state, with symmetric 95% persistence and standardized daily return emissions centered at ±0.10 |
| Filter with Zarattini context | Same filter plus a fixed shift of ±0.20 in log odds for an up or down SPY breakout |

The probabilities express model assumptions. They have no empirical calibration.
Start each symbol independently with 252 prior observations. Use raw causal
features, skipping the pooled normalizer. Every arm requests a signed unit
exposure with the same wide protective geometry. The simulator enforces
next-open fills, fees, impact, borrow, gaps, whole shares and the 20-session
limit. The long, short and cash diagnostics supply fixed references. Calendar
years slice a single continuous equity path, so they are correlated.

## Zarattini indicator

[Zarattini, Aziz and Barbon](https://concretumgroup.com/wp-content/uploads/2026/02/Beat-the-Market.pdf)
study intraday SPY momentum. The project uses five-minute bars, half-hour
checkpoints and a volume-weighted typical-price approximation to VWAP. The
indicator compares the completed bar with the prior 14 sessions' mean absolute
move from the open at that same time. The upper band uses the higher of the
open and prior close, the lower band the lower of the two. Volatility uses
14 completed close-to-close returns. The long exit threshold is the higher of
the upper band and VWAP, the short exit threshold the lower of the lower band
and VWAP. These flags are available for separate intraday research.

The daily adaptation uses only the 15:30 New York signal, assumed available
at 15:45. It tests persistence into the next session. It cannot reproduce
intraday entries, closing-auction exits or leveraged results from the paper.
Alpaca SIP split-adjusted bars supply context only. The original Yahoo bars
still determine every fill, corporate action and holding return. Historical
publication times and revision vintages are unverified.

The feature module exposes readiness, signed breakout, band width parameter,
relative distance to VWAP and realized volatility. Only direction enters this
comparison. A missing bar invalidates subsequent VWAP checkpoints that day.
Missing historical slots, short days and late readings cause explicit
unavailability. No earlier value is carried forward. An unavailable signal
adds zero evidence to the filter. Existing RL input dimensions remain frozen.

## Reproduce

With the original dataset specified in the protocol and Alpaca credentials
for any uncached months, run from the repository root with a fresh output path.

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_zarattini.py --output artifacts/zarattini-v1
```

Monthly SPY chunks live in `data/raw/zarattini/`. The downloader uses the
shared historical request pacer. Changed source bars fail the pinned comparison.
The training-era diagnostic covers the original 22 stocks and four ETFs from
January 2018 through December 2, 2020. It requires the original buy-and-hold
paths. See `summary.json` for all arms, coverage, decision criteria and
short-side results. Each arm also saves one complete JSON path per symbol.
Reused training history cannot establish future performance.
