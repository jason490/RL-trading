# One-session and ten-session forecasts

The [entry study](../results/peer-payoffs-2026-12-26/README.md#entry-cost-comparison)
found that the forecasts include a full round trip even when the trading
account can maintain exposure across sessions. This [fixed comparison](../configs/experiments/holding_horizon.json)
tests a longer payoff horizon with identical training examples and
decision rules. The [five-session forest](position-payoffs.md) used
different starting inventories and requested a new direction only once
every five sessions. Here the model makes a fresh decision every day.

## Causal labels

Use the original 22 stocks and four ETFs with seven daily inputs. For
each completed decision bar simulate short and long from separate flat
$100,000 accounts. The first horizon uses one session and the second
uses ten. Submit the same direction at each next open in the scenario.
The simulator can resize shares or exit and reopen after a protective
fill. Include all fees, impact, borrow, dividends and splits. Process
opening protection and liquidate residual inventory at the following
open. Use the cumulative net return for each direction and horizon.

Both targets become eligible together at release of the later exit bar.
This conservative cutoff purges even the shorter labels when the longer
ones overlap the probe. A decision on December 2, 2020 or earlier cannot
use any later outcome for the study. Omit the final ten execution dates
from prediction errors and retain all decisions in the account replay.

## Matched estimation and decisions

Fit one four-output ridge regression per bootstrap sample. Each column
has its own coefficients and intercept. One-session and ten-session
forecasts share training dates, normalization, 20-session circular block
samples, penalty and seeds 11, 23 and 37. For each year and seed, restore
the 16-member ensemble and both sets of direction decisions for all three
possible prior requests. This produces nine ensembles in total.

Start long and keep the previous request unless a forecast beats it by
more than six basis points plus the paired bootstrap standard deviation.
Cash has a zero forecast. Apply the same rule separately at each horizon,
with the original constraints, mandatory exits and daily decision cadence.
The labels are flat-start scenarios. They cannot fully capture the
inventory and stop history of a continuous account.

## Criteria and reproduction

Ten-session squared error must improve on the eligible historical action
means overall and in at least two years. Require higher net returns than
the one-session and always-long controls. The paired gain must remain
positive after subtracting the strongest date's accounting contribution.
Apply the [stock, ETF, median and drawdown tests](research-loop.md#development-targets)
to the seed mean and at least two seeds. Do not tune the horizon, access
development or retired-test returns, or promote on these training years.

Using the retained peer payload and original daily dataset, run
`PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.horizon`.
From a clean committed checkout, launch the single-use CPU controller
`rl_stocks.runtime.colab.horizon` with `--cli-python` set to the existing
CLI interpreter. Verify the kernel and one-hour expiry before installing
dependencies. The study uses a 15-minute retrieval and shutdown reserve,
minute metering and verified release. No automatic retry.

## Replaying the completed study

Use the [saved results](../results/holding-horizon-2026-12-26/README.md)
and retained local artifacts to reproduce the comparison offline. The first
command verifies the accepted archive, restores the models and replays all
six paths per instrument plus the always-long control. The second checks
the frozen mean forecasts against the resulting request counts.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_horizon.py artifacts/colab/rl-stocks-cpu-331e8d89028a --output artifacts/holding-horizon-v1/verified.json
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.horizon_requests
```

The dated evaluation is a sorted, indented copy of the verified JSON.
The request audit reads that exact copy and the nine retrieved files.
The seven price inputs contain no text or sentiment features.

## Frozen error attribution

The [error audit](../results/holding-horizon-2026-12-26/README.md#what-improved-in-the-forecasts)
splits each pair of forecast errors into their sum and difference, each
divided by the square root of two. Their squared values sum to the two
original squared errors. For each component, subtract the same-date
cross-sectional mean to isolate the residual. Multiply the squared mean
by the instrument count to measure the shared part. Repeat within stocks
and ETFs. This calculation uses realized labels for reporting only.
