# Post-rewrite usage docs and unused-file cleanup · December 30, 2026

This is diagnostic maintenance after the Section 8 rewrite. Getting-started
and category guides now document the unified `rl-stocks` CLI, derived
panel cache, feature-pipeline wrapper and portfolio wrapper. The unused
root audit file was removed. Git history still holds that file.

[CLI usage](../../docs/cli.md) ·
[Rewrite record](../structural-rewrite-2026-12-30/README.md) ·
[Cleanup](cleanup.json)

## Documentation

The rewrite record, architecture, testing and verification pages already
described the engineering change. Usage commands lived only in code.
[README](../../README.md), [setup](../../docs/setup.md),
[datasets](../../docs/datasets.md), [features](../../docs/features.md),
[storage](../../docs/storage.md), [simulation](../../docs/simulation.md),
[environment](../../docs/environment.md),
[capabilities](../../docs/capabilities.md),
[research loop](../../docs/research-loop.md),
[model roadmap](../../docs/model-roadmap.md) and
[plan](../../plan.md) now point to the current commands and wrappers.

## Cleanup

Removed tracked `improve.md` (71,596 bytes). No current guide, test or
module imported that file. `plan.md` and `plan.html` remain. Historical
study scripts, earlier study results, the original dataset, the usage
ledger, the frozen forward checkout, unique models and `.runtime`
recovery records remain.

No Colab session was allocated. No fitting, promotion or orders.
The last completed comparison remains the seed-11 open-hold screen.
