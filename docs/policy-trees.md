# Learning the whole trade decision

[Completed results and sector comparison](../results/policy-trees-2026-12-30/README.md).
No seed passed. To verify the additional sector breakdown against local
frozen fits, run `python -m rl_stocks.evaluation.policy_breadth` with
`PYTHONPATH=src`. To use only public summaries, see the
[interactive explorer](sector-diagnostics.md#explore-the-saved-results).

The [registered comparison](../configs/experiments/policy_trees.json)
asks whether a model can learn a direction and three independent protective
distances together. The [account audit](../results/sector-diagnostics-2026-12-29/README.md)
found that holding limits and protective fills interrupted exposure much
more often than requested reversals. The leading ridge model forecast a
short horizon while its positions could last 20 sessions.

This study uses the general idea of [learning a policy tree from action
scores](https://www.gsb.stanford.edu/faculty-research/publications/policytree-policy-learning-doubly-robust-empirical-welfare).
Our scores come from replaying all available actions in the same simulator.
They estimate outcomes under assumed execution and liquidity. They cannot
establish causal market impact or executable historical borrow availability.
There is no treatment propensity estimation here.

## What the model chooses

An action requests cash, long exposure or short exposure. For either
direction the model chooses tight or wide settings separately for each
distance. That gives 17 choices including cash. The stop can be 1.625
or 5 ATR from entry reference. The near target can be 2.375 or 8 ATR away.
The zone width can be 1.1875 or 4 ATR. The [simulator](simulation.md)
retains the original price checks, whole shares, dividend and split handling,
gap priority, near-target scale-out, holding limit, fees, impact and borrow.
Signed exposure is capped at 100%. A cash decision has zero log return.

The decision at the preceding close uses the 19 [separated
inputs](eligible-carry.md). The first evaluation open is January 2, 2018.
Blocks contain 20 trading sessions counting forward or backward from that
anchor. Repeat the chosen request while invested. After a full exit or
rejected entry the account stays flat until the next block. This design can
miss a rebound. A repeated request can resize an existing position, including
after a partial exit. A new calendar year does not interrupt an open trade.

## What each fit can see

Each training label starts flat at $100,000. For every action record
the logarithm of ending equity divided by starting equity. Release the
vector only at availability of the twentieth close, including for early
exits. Purge releases at or after the first prediction in each annual fold.
Fit normalization only on those eligible rows. The terminal 16 sessions
have no label. Keep them for mark-to-market account evaluation.

| Execution year | Eligible training dates | Training rows | Evaluation anchors | Fully labeled rows |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 87 | 2,262 | 13 | 338 |
| 2019 | 100 | 2,600 | 13 | 338 |
| 2020 through December 2 | 113 | 2,938 | 11 | 260 |

All 26 original instruments move together in circular bootstrap samples of
three consecutive anchors. For seeds 11, 23 and 37 train 16 trees per year.
Use at most two splits along each path. Try the three quartiles for each
input, choosing the split with the largest improvement in total training
utility when each child takes its best action. Require 20% of all resampled
rows and at least 12 distinct dates in each child. Average the 16 leaf
score vectors and use the highest mean, breaking ties by menu order.
The root comparison uses the identical resamples with no splits. The
model has no symbol identifier, sector label, news or future return input.

## How to judge the result

Freeze all nine annual fits. Keep the original 22 stocks, four ETFs and
85 additional stocks separate. The last group uses the original market
context. The dates are familiar and stocks with complete history can be
unrepresentative. A passing comparison still needs independent new dates.

Use identical dates, cost assumptions and starting capital. Reconcile
holding paths to their previous checksums. Compare continuously funded
accounts to matched holding, cash, daily long with wide protection and
unsplit roots. Report the existing separated long/short ridge results on
the same accounts. Record forecast errors on complete original blocks and
report short contributions and declining stocks separately.

For each comparator subtract its daily dollar P&L from policy P&L and
divide by initial capital. Remove the largest day and separately the
largest calendar month from this sum. This measures concentration with
the remaining positions held fixed. It does not simulate a new path.

Each group needs mean excess of at least −2 percentage points over holding
and a positive lead over each other control except the descriptive ridge
comparison. Each condition must also hold after both removals. Limit extra
mean maximum drawdown to two points, beat holding in at least two calendar
years and require median stock excess at least −2 points in each stock
group. Apply all gates jointly to the seed mean and to two of three
individual seeds. No checkpoint search. Close a failed hypothesis without
changing gates, testing later years or promoting weights.

## Reproduction

Use the [setup](setup.md) and [Colab](colab.md) guides. Rebuild the original
feature payload before deriving the registered labels. Only the compact
payoff payload goes to the worker. The single-use job checks the current
kernel before installation, allows one hour with 900 seconds reserved for
retrieval, and has a 0.25-unit job limit. Never delete its claim to rerun.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.training.supervised.policy_trees_data
.venv/bin/python -m rl_stocks.runtime.colab.policy_trees --cli-python "$COLAB_CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.policy_trees "artifacts/colab/$SESSION" --output "$REPORT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$REPORT"
```

Use the verified session name and a new report path. Inspect the cleanup
audit and repeat its command with `--remove` for verified duplicates.
Keep the model JSONs, completion manifest, original archive, ledger,
evaluation and cleanup records. The report stores monthly equity changes,
annual returns, all symbol outcomes and the 17-arm choice counts.

Risk summaries give mean daily return volatility, Sharpe ratio (252 sessions
per year and zero risk-free rate), total traded notional per initial dollar
and average costs in dollars for both the model and the matched holding.
