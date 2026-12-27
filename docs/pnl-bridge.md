# Overnight and intraday saved-fill bridge

This fixed descriptive diagnostic covers the two accepted update-guard arms,
selected and final checkpoints, and all original26 development symbols. No fit,
new prediction, provider access, Colab, retired-test access or checkpoint choice.
Commit this method before opening immutable bars for the actual diagnostic.

For prior quantity q, split s, post-split whole quantity Q=trunc(q*s), previous
close C0, current open O and close C, the exact equity-change identity is:

`q*(s*O-C0) + Q*(C-O) + sum(delta*(C-reference_fill)) + Q*dividend - fees - impact - borrow`

The first term includes fractional split cash-in-lieu. Actual signed fills are
used in simulator order, including gap targets whose timestamps can differ from
execution order. Impact must equal signed delta times actual-minus-reference
fill price. Event quantity chains, closing inventory, equity chains and every
session's sum must reconcile within1e-5 absolute/1e-9 relative dollars; terminal
sum also reconciles. All inputs must be finite and only complete matched
2021–2023 validation paths are accepted. No inferred OHLC path or target/stop
ordering replaces actual fills.

Reconstruct the declared holding baseline with its original first-open whole
share entry, corporate actions and costs; require exactly matching saved equity
and sessions. The holding baseline does not pay short borrow. Report equal-symbol
stock/ETF component differences in percentage points of original capital.
The inherited intraday and fill-to-close terms offset inventory changes; neither
alone is the causal value of a fill. Overnight difference is actual portfolio
exposure arithmetic, not proof that holding-rule removal would achieve it.
Changes to policy/protection would alter subsequent actions and equity.

Run after committed implementation:

```bash
PYTHONPATH=src .venv/bin/python scripts/diagnose_guard_bridge.py \
 --output results/guard-bridge-2026-10-22/summary.json
```

The script verifies exact accepted reports/panel and immutable dataset accounting,
opens only development episodes, retains source hashes and compact per-symbol
component totals, and checks source immutability afterward. No raw bars are
included in the public summary. Original source/data/ledger remain retained.

40 focused checks pass before actual execution, including synthetic long/short,
fractional splits, dividends, partial exits, reversals, borrow, ordered fills,
corrupt quantities/costs/equity, and hand-calculated holding reconstruction.
Actual results pending. No policy promotion follows from this diagnostic.


## Actual bar-backed cash-flow bridge

Committed method96dddd9 precedes four accepted phases/104 episodes. Every
policy/holding session reconciles (worst error1.28e-10 dollars); source hashes
unchanged, no fitting/new prediction/provider/Colab/test access. Guard final
ETF excess−13.3541pp comprises overnight−7.6351, inherited intraday−1.2040,
fill-to-close−1.5044, dividends−0.4841 and fees/impact/borrow−2.5265pp.
Overnight differences are substantial, not proof of a holding-rule cause. Next
fixed partition by inherited side and preceding actual exit reason before any
intervention. Project38.39201565 unchanged, all sessions stopped.
[Evidence](../results/guard-bridge-2026-10-22/README.md).


## Fixed overnight partition

Partition all four accepted phases by inherited flat/long/short side and the
preceding session's neither/protection/holding/both exit flags; initial session
has its own flag. Retain all15 buckets and actual partial-target overlap. No
current-session events label the preceding overnight move. Report policy and
holding overnight contributions and their difference, scaled by original equity,
with equal-symbol stock/ETF means. Counts and component sums must reconcile to
the original exact bridge. Flags are descriptive associations, never proof that
removing an exit would reproduce holding.41 focused tests pass before actual
execution. Run the same script to a new output directory; preserve prior output.


## Actual overnight partition complete

Fixed methoda19f350, four phases/104 episodes;41 focused checks and exact
bar-backed bridge pass, sources unchanged. Guard final ETF overnight excess
−7.6351pp splits flat-after-holding−3.1580, inherited short−4.3602,
flat-after-protection−0.6304 and long+0.5135pp. Guard selected same holding
rule gives flat-after-holding−0.1277pp; no fixed performance ceiling or causal
rule-change benefit established. Both short timing and missed exposure matter.
Diagnostic sequence complete; choose a distinct preregistered learning
hypothesis before new allocation, preserving short/holding/absolute gates.
Guard closed, no promotion. Project38.39201565 unchanged, all sessions stopped.
[Evidence](../results/guard-overnight-2026-10-22/README.md).

## Attribution for the frozen payoff distribution study

The December 25 diagnostic covers the [three daily seeds and always-long
control](../results/payoff-distribution-2026-12-24/README.md). The volatility
paths are identical to the control. Use only the original 26 symbols, training
anchor on December 29, 2017 and 736 executions through December 2, 2020.
The development-only default remains unchanged. An explicit training scope
checks the episode label, endpoints and length. The driver verifies the
dataset checksum and the complete per-arm path digests, including holding,
against the immutable published evaluation.

Rebuild decisions directly from frozen annual weights and available features
at each five-session boundary. Preserve all costs, protective orders, partial
exits, holding limits, overnight gaps and account state. Compare overnight
moves, intraday returns including all fill effects, dividends and costs
against holding using the accounting identity above. Group by stock and ETF
and retain all three seeds and the control. Use only the previous session's
exit flags to partition overnight effects. Treat near-target partial exits
and holding-limit overlap as a separate bucket. All contributions are additive
percentage points of initial capital, including the calendar-year breakdown.
They do not estimate the effect of removing particular rules.

Run from the repository root with the accepted Colab models and cached
dataset available. The command writes immutable `exposure-attribution.json`
beside the study's evaluation. It never fits a model or changes a gate.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.exposure_attribution
```

## Sensitivity to entry dates

Use the exact always-long control and its matched holding reference from
the December 24 study. Fix all 20 offsets from 0 to 19 before examining
results. Shift the first decision, both first executions and all aligned
inputs by the same number of sessions. Start each account flat at $100,000
and keep the common December 2, 2020 end. Keep costs and all rules active.
Require offset zero to reproduce the original paths and attribution. Use
all symbols and report all offsets, including negative results, separate
stock and ETF means, median stock excess and overnight components. The
date windows overlap heavily. This is a sensitivity check, with no
optimization, checkpoint selection, new forecasts or deployment decision.

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.entry_schedule`
from the project root. The output is an immutable `entry-schedule.json`
beside the December 24 study.

## Relative share counts

The [December 27 audit](../results/exposure-timing-2026-12-27/README.md)
checks four frozen predictors and the always-long control on 736
training-window sessions. Run from the root with the original archived
models and local datasets.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.exposure_timing
```

For each account take the signed share count divided by passive shares
before each of 735 nights and after split processing and opening fills
on each of 736 days. Compute each period separately. If the ratio is
`r` and the corresponding passive price gain is `h`, the difference
from passive comprises the following terms.

* Average exposure contributes `(mean(r) - 1) * sum(h)`.
* Variation over time contributes `sum((r - mean(r)) * h)`.
* For daytime moves add each later fill's signed quantity change times
  the close minus its reference price. Record fees, impact, borrow and
  dividend differences separately.

Classify flat nights by the prior close. Give the last closing stop,
target or holding limit precedence, then classify a zero request as
cash and any remaining flat night as unfilled. These groups partition
only the flat part of overnight performance. Reconcile each account
before averaging by asset group and seed. Share ratios measure units
relative to passive shares and can differ from fractions of equity.

## Drawdown windows

Replay the [12 paired comparisons](../results/directional-choice-2026-12-27/transfer.json)
on the 22 original stocks, four original ETFs and 85 additional stocks.
Verify both policy and passive paths before using any window. Include
initial equity. For tied maximum losses use the first trough and the
latest preceding high. A monotone account has an empty interval.

For each account compute net long and short contributions by subtracting
marked P&L through the peak from marked P&L through the trough. Independently
sum overnight, daytime including fills, dividend and cost flows after the
peak through the trough. Each breakdown must equal the account's reported
drawdown, expressed as a percentage of peak equity. Use holding equity at
the model peak for the passive breakdown over those same dates. Also
report passive maximum drawdown using its own dates for the original gate.
Keep the two comparisons separate.

For calendar concentration report the distribution of trough months and
split cumulative model excess at the December 31, 2019 close in percentage
points of initial capital. Use equal account and seed weights. A common
period for the next risk investigation requires a strict majority of
separated long-or-short account troughs in the same month on **each** stock
panel, pooling all three seeds. Report ETFs separately. Dates and declines
are descriptive only. This diagnostic cannot change a promotion decision.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.drawdown_windows
```
