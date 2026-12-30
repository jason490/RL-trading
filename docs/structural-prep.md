# Structural preparation

This freeze prepared the repository rewrite. It does not change the
simulator, datasets, research protocol, or any closed study result. It is
reproduction evidence, not a new hypothesis.

## Frozen contracts

[`configs/experiments/structural_prep_freeze.json`](../configs/experiments/structural_prep_freeze.json)
pins the current default simulator, original dataset identity, research
protocol constants, and the December 30 protocol hashes.

- Default `SimulationConfig.max_holding` remains 20. Values above 20 stay
  rejected.
- Closed studies keep dataset
  `cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b`.
- Seeds remain 11/23/37. Screening stays on 2018–2020. Reused 2021–2023
  results stay exploratory. Retired 2024+ bars stay closed.
- Open-hold, execution-gap, and expanded-transfer protocol hashes stay
  unchanged.

The current `simulator.py` hash is the freeze baseline. Older closed-study
pins of that file are historical and are not reverted.

## Closed-study registry

[`results/registry.jsonl`](../results/registry.jsonl) inventories every dated
`results/` directory. Each row records README presence, kind, status,
protocol identity when discoverable, dataset identity when present, and
promotion. No row claims promotion.

Regenerate the inventory with:

```bash
PYTHONPATH=src .venv/bin/python scripts/write_study_registry.py
```

The registry is a reproduction map. It does not move study modules.

## Colab checks

The canonical owned-CPU check now lives in
[`src/rl_stocks/runtime/colab/guard.py`](../src/rl_stocks/runtime/colab/guard.py).
Unpinned callers, including [`models/policy_trees.py`](../src/rl_stocks/models/policy_trees.py),
use that runtime guard. Fitting still requires the owned Colab CPU worker.

These hash-pinned files keep the older import from
`training/recurrent_sac_learner.py` so closed-study source checks still match:

- `src/rl_stocks/training/recurrent_sac_learner.py`
- `src/rl_stocks/training/recurrent_loop.py`
- `src/rl_stocks/training/recurrent_comparison_worker.py`
- `src/rl_stocks/training/supervised/boosting_runner.py`

`runtime/colab/jobs.py` still dispatches plan versions 2–51. Recent studies
already use dedicated `ExpiringSupervisedJob` modules. Both paths stay.

## Rewrite boundary

The [Section 8 rewrite](../results/structural-rewrite-2026-12-30/README.md)
quarantined unpinned closed-study modules, added a derived panel cache and
unified CLI, and reproduced closed studies without refitting. Hash-pinned
files stay at their original paths. The original `dataset.json` identity
stays unchanged. Fitting still requires an owned Colab CPU worker.
Current commands and wrappers are in [CLI usage](cli.md).

The [December 30 cleanup](../results/pre-rewrite-cleanup-2026-12-30/README.md)
removed verified duplicate staging and caches while leaving this freeze
and the closed-study record in place.
