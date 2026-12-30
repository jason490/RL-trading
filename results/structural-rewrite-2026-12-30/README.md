# Section 8 structural rewrite · December 30, 2026

This is engineering evidence, not a new trading result. The frozen
simulator, original dataset identity and research protocol stay in place.
Published comparisons were reproduced without refitting. No promotion and
no orders. This diagnostic records the rewrite only.

[Protocol freeze](../../configs/experiments/structural_prep_freeze.json) ·
[Rewrite manifest](../../configs/manifests/structural_rewrite.json) ·
[Reproduction](reproduction.json) ·
[Cleanup](cleanup.json)

## What changed

Unpinned study modules moved into `legacy_studies/`. Thin shims remain at
the old import paths. Hash-pinned files, the tanh numerical closure and
the dirty working-tree files stayed at their original paths.

The platform now includes a derived panel cache, a feature-pipeline
wrapper, a portfolio wrapper around the frozen simulator, and a unified
`rl-stocks` CLI. Earlier studies still read the original `dataset.json`.

## Reproduction

Local no-fit replay matched the published execution-gap and
expanded-transfer `replay.json` files. Retrieved Colab sessions for
policy trees, sector leads and VIX still scored to the published
evaluations. Open-hold hashes matched; holding, always-long and the
supervised ridge replayed from saved weights. PPO weights were not
retained, so PPO stayed an artifact check. The frozen forward checkout
at `8e2f96d` was verified and left unchanged.

Colab CPU no-fit replays ran from clean source `4624283` in Python
3.13.18. The first parallel launch stopped execution-gap session
`rl-stocks-cpu-d78bc2b1ee36` after isolated metering saw a second
assignment. Expanded-transfer session `rl-stocks-cpu-ad25b8be9ae4`
completed and matched published `replay.json`
`646bbfe720b34f39fee191071af7e88e5b58c1226ea4b07b79c32965e3fff47a`.
Sequential execution-gap session `rl-stocks-cpu-a5ec7d0b1c8d` then
matched published `replay.json`
`fb683c143a6b7b329b2098719c0ccea82d01d02ecfeecf9112144e2c19cfc873`.
All three owned sessions stopped. Project units 42.49742303475275.

The last completed comparison remains the seed-11 open-hold screen.
This rewrite does not reopen that hypothesis.
