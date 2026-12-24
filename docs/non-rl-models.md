# Supervised trading models

The project compares models that learn from labeled outcomes with RL policies
that learn through simulated interaction. **Indicators are inputs only.**
They never place trades, set exposure, override model probabilities or close
positions. Fixed rules are historical diagnostics or benchmarks only.

See also [position-aware regression](position-payoffs.md) for the separate study of payoff size and switching costs.

## Why separate direction from execution

The RL policy learns signed exposure, stop distance and two take-profit
parameters together. The [saved SAC comparison](../results/recurrent-offpolicy-fit-2026-10-31/README.md)
shows higher fitted returns and weaker development returns at the final
checkpoint. This is consistent with overfitting, although market differences
and execution also matter. Supervised models let us measure forecast quality
separately from the simulated trading results.

| Model | What it learns |
| --- | --- |
| Multinomial logistic regression | Regularized weights for each feature and class, with a deterministic solver |
| Extremely randomized trees (Extra Trees) | Nonlinear feature combinations from 64 trees using randomized split thresholds, evaluated with seeds 11, 23 and 37 |

The [fixed protocol](../configs/experiments/direction_classifiers.json)
uses the same 26 symbols, dates and execution rules for both. Each classifier
learns which of short, cash and long would have yielded the most net cash
from a flat account at the next open through that session's close. Labels
include protective fills, entry and liquidation costs and short borrow.
Ties favor cash. The only label inputs are completed simulated outcomes.
The model never sees the future winner or the eventual declining-stock cohort.

For trading evaluation the highest predicted probability chooses direction,
with ties flat. Protective coordinates are fixed across classifiers. A
continuous account can carry positions for up to 20 sessions. As a result,
single-session classification quality and multi-session returns can differ.
The study measures both. There is no threshold tuning or checkpoint selection.

## Feature comparison

Both model families use the same seven daily features. The second arm adds
five SPY context fields from [Zarattini, Aziz and Barbon's intraday research](https://concretumgroup.com/wp-content/uploads/2026/02/Beat-the-Market.pdf).
They are readiness, signed breakout, same-time noise magnitude, relative VWAP
distance and realized volatility. None receives a hand-assigned trading weight.
The existing RL model schemas stay frozen.

The feature module uses regular-session five-minute Alpaca SIP bars with
split adjustment. At 15:30 New York time it measures absolute movement from
the open over the prior 14 sessions at that same time. Gap-adjusted anchors
use the higher and lower of the opening price and prior close. VWAP uses
volume-weighted typical prices. Volatility uses 14 completed daily returns.
The daily join assumes 15 minutes of publication lag. A missing VWAP prefix,
missing historical slot, late publication or short day produces an explicit
unavailable vector. No stale data is carried forward. Historical vintages
are unverified. Yahoo bars alone determine daily fills and corporate actions.

## Reproduction and controls

1. Run `PYTHONPATH=src .venv/bin/python scripts/prepare_direction_classifiers.py`
   with the pinned original dataset. Missing months require Alpaca credentials.
   The historical downloader uses the shared request pacer. Source changes
   invalidate the comparison. The resulting training-only payload has 32,188 rows.
2. The Colab CPU worker fits each year using labels available strictly before
   the first decision of that year. Fit rows start in 2016. Probe executions span
   2018, 2019 and 2020 through December 2. Normalize each fold independently.
   The last unresolved label is purged. Preprocessing never uses the probe.
3. The reviewed controller `rl_stocks.runtime.colab.direction` uses the shared
   ledger, a single-use claim and a 0.25-unit study cap. It checks the kernel,
   retains model parameters and probabilities, verifies shutdown and compares
   portable predictions with native probabilities. It cannot restart a stopped job.
4. Compare multiclass Brier scores with historical class frequencies and report
   net stock and ETF returns, median stock excess, drawdowns and short-side P&L.
   These are internal training folds. Development and retired history stay closed.

## Replay the completed study

With the original immutable datasets and retrieved session folder present, run
the offline evaluator from the repository root. This command verifies the
downloaded archive, fold identities, normalization, model hashes, prediction
parity and matched holding paths. It performs no fitting or allocation.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_direction_classifiers.py \
  artifacts/colab/rl-stocks-cpu-cec8304baa48 \
  --output artifacts/direction-classifiers-v1/verified.json
```

The [study report](../results/direction-classifiers-2026-12-22/README.md)
includes all eight comparisons. Each cell in the JSON records monthly cumulative
returns in `history.monthly_cumulative` and mean annual account returns in
`history.annual_mean_returns`. Each pair follows `history.columns`. Returns
are fractions. The final December observation ends on December 2, 2020.
The 24 portable model files are in `retrieved/artifacts/classifiers/` inside
the local session folder. Git contains the metrics and checksums only.

The earlier [fixed-rule diagnostic](../results/zarattini-2026-12-22/README.md)
is archived. Its code is available at revision `de2d847`. Its losses do not
answer whether a learned classifier benefits from those inputs.
