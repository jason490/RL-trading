# Forecasting shared exposure

The [preceding diagnosis](../results/holding-horizon-2026-12-26/README.md#what-improved-in-the-forecasts)
attributed the ten-session model's error reduction to the direction
shared by instruments. Its decisions still matched always long.
This [fixed study](../configs/experiments/panel_payoffs.json) tests whether
a nonlinear model can turn a forecast of the panel average into useful
changes in exposure. It cannot distinguish one stock from another.

## Sample and fit

Take the same 26 accounts at each completed decision time. Require
identical execution and label release times. Average the seven original
indicators across accounts. The two separate targets average short and
long net payoffs from the [ten-session scenarios](holding-horizon.md).
Release them only when the liquidation bar is available. The training
payload contains 2,497 dates, including the final ten dates with no
scorable outcomes. Prices come from a retrospective universe.

Fit an expanding model before each year in 2018–2020. The eligible
past dates number 1,750, 2,001 and 2,253. Freeze normalization on
those dates. Score 251, 252 and 223 dates and execute 251, 252 and 233.
Use identical 20-session circular block draws for both models. For
each of seeds 11, 23 and 37, use 16 replicates of ridge and 16 of
Extra Trees with 32 trees each, depth at most four and at least 60
samples per leaf. Export numeric parameters and verify all native
forecasts and requests. Each fit is final. No checkpoint selection.

## Comparison

Use the same daily switching rule and 26 separate accounts as in the
horizon experiment. No change to stops, holding limits, costs or execution.
Compare trees with ridge and always long. Require positive gains against
both after subtracting the strongest paired day for each comparison.
Long minus short forecast error must improve on both ridge and the
eligible historical mean overall and in at least two years. Require
the [stock, ETF, median and drawdown criteria](research-loop.md#development-targets)
at the seed mean and in two seeds. Profit from shorts on declining stocks
is a reporting metric. No development or retired-test selection. No promotion.

## Operations

Build the immutable training input with
`PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.panel`.
The single-use `rl_stocks.runtime.colab.panel` controller takes the
existing CLI interpreter via `--cli-python`. Use a clean checkout,
the shared usage ledger and allocation lock. Verify the CPU and default
Python kernel before setup. Meter every minute. The job has a one-hour
timeout with 15 minutes reserved for retrieval and shutdown, a 0.25-unit
job allowance and no automatic retry. Retain the archive and restored
models. Remove a verified duplicate upload only after replay and shutdown.

## Offline verification

Run with the retained session, original daily dataset and panel payload.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_panel.py artifacts/colab/rl-stocks-cpu-71fc63b7effb --output artifacts/panel-payoffs-v1/verified.json
```

The evaluator checks the archive, model hashes, metadata, forecast
restoration, reference account paths and original error audit. Compare
the parsed JSON with the [dated evaluation](../results/panel-payoffs-2026-12-26/evaluation.json).
The [report and chart](../results/panel-payoffs-2026-12-26/README.md)
show why neither method advanced. Do not start the closed controller again.

## Overlap diagnostic

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.panel_overlap`
to reproduce the [overlap analysis](../results/panel-payoffs-2026-12-26/README.md#overlapping-outcomes).
Partition scored start dates by index modulo ten across year boundaries.
For each model and seed compare directional squared errors with the
eligible annual historical mean. Average losses across seeds before
computing the pooled reduction. Verify each outcome's release against
the session ten rows ahead. Exclusions include the entry and exit opens.
The search for the largest overlapping savings is descriptive only.

## Preregistered robust loss comparison

The [Huber comparison](../configs/experiments/robust_panel.json) asks
whether limiting the influence of large training errors reduces reliance
on overlapping extreme outcomes. Run
`python -m rl_stocks.training.supervised.robust_spec` to check the saved
evidence and input identity locally without writing another dataset.
The preflight verified the original 2,497 rows. The [completed study](../results/robust-panel-2026-12-26/README.md) failed both gates.

Use identical folds, draws, costs, features and execution in both arms.
Do not add strategy inputs to this comparison. Compare Huber with
paired ridge and the past mean on the original uncapped squared errors.
Require positive savings even after excluding all labels touching any
one session. The economic checks still use actual simulated net returns.
This remains a retrospective study with no selection or trading authority.

Run `python -m rl_stocks.training.supervised.robust` to write the verified
payload. From a clean checkout with the shared ledger and locked environment,
use `python -m rl_stocks.runtime.colab.robust --cli-python "$CLI_PYTHON"`
once, with the existing Colab CLI interpreter. Verify the accepted archive
and run `python scripts/evaluate_robust.py artifacts/colab/SESSION --output OUTPUT`
with the recorded session and a new report path. Verification recomputes all
288 side-specific gradients. Evaluation also checks nine ridge export hashes
and three full control paths against the earlier comparison. The overlap
test applies to both reference forecasts independently in each seed and
on mean squared losses across seeds.
