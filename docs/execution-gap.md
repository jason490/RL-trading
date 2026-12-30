# Always-long execution gap

The [fixed protocol](../configs/experiments/execution_gap.json) measures how
much of the always-long versus matched-holding gap comes from the 20-session
exit and target-zone exits. The default [simulator](simulation.md) stays
frozen. Diagnostic variants live in a versioned config used only by this
study.

## Replay

Use the original immutable daily dataset and the original 26 evaluation
symbols. Replay matched buy-and-hold and the fixed always-long request
`[1, 1, 1, 1]` under the current simulator, then with the holding limit
disabled, the target-zone exits disabled, or both. Stops, costs, whole
shares and the 100% cap stay active. Training executions cover
January 2, 2018 through December 2, 2020. Reused development episodes
start on January 4, 2021 and end on November 30, 2023. Keep the two
windows separate. Do not fit, select or open retired 2024+ bars.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.execution_gap
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.execution_gap
```

The Colab CPU job uses the same audit after a clean committed source tree:

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.execution_gap --cli-python "$COLAB_CLI_PYTHON"
```

Always-long matches holding when 2018–2020 stock and ETF mean net returns
are each within 2 points of matched holding and mean drawdown is no worse
by more than 2 points. The gap is mainly the holding limit or target zones
when current always-long does not match holding and disabling that
constraint, or both, recovers at least half of the 2018–2020 all-panel
net deficit. Reused 2021–2023 results cannot choose the next study.

## Result

The [December 30 replay](../results/execution-gap-2026-12-30/README.md)
found that always-long under the current simulator returned 43.28% on
2018–2020 versus 56.45% for matched holding. Disabling the 20-session
exit recovered 83% of that 13.18-point deficit. Disabling target-zone
exits did not recover the gap. Disabling both recovered 95% and left
always-long 0.67 points behind holding. Always-long did not match
holding. The declared next study is a versioned simulation contract.
Reused 2021–2023 results stayed exploratory. Colab CPU session
`rl-stocks-cpu-415df26516fa` matched the local replay. The first
allocation stopped after the decision reader expected group summaries
at the wrong level. Both owned sessions stopped.

## Interpretation

These paths characterize friction. They are not a learned model, a
promotion, or a change to closed-study gates. Declining stocks are an
ex-post reporting cohort only.
