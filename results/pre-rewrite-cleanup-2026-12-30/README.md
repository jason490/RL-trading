# Pre-rewrite cleanup · December 30, 2026

Removed verified-redundant local files before a later structural rewrite.
Earlier study results, the simulator freeze, datasets and the research
protocol are unchanged. This is maintenance evidence, not a new hypothesis.

## What moved

Six December 30 Colab sessions lived only under temporary source checkouts.
They were copied to `artifacts/colab/` with matching recovery records and
claim files:

- `rl-stocks-cpu-6c1394db6b15`
- `rl-stocks-cpu-e211eb88ad85`
- `rl-stocks-cpu-6370961bba71`
- `rl-stocks-cpu-a351f82bbfe0`
- `rl-stocks-cpu-11999f040c86`
- `rl-stocks-cpu-415df26516fa`

Published open-hold evaluation and execution-gap replay files still match
the retrieved copies.

## What was removed

- Seven completed staging worktrees under `.runtime/`, after hash checks
  against retained datasets, source and `artifacts/colab/`.
- Seven upload archives whose members matched retained Git blobs, dataset
  files or raw snapshots. Two expanded-transfer archives each contained one
  identical duplicate of `configs/universes/stock_research_132.json`.
- Regenerable `__pycache__`, `.pytest_cache` and `.ruff_cache` files.
- Fourteen empty leftover directories under `artifacts/`.

Observed free space increased by 1,623,347,200 bytes. The workspace is
about 21 GiB. Exact paths and hashes are in
[cleanup-summary.json](cleanup-summary.json).

## What remains

- Immutable `data/`, `.venv`, `.runtime/python` and the usage ledger
- Frozen forward checkout `.runtime/forward-source-dec30` at `8e2f96d`
- Unique models, compact curves, `artifacts.tar.gz` acceptance archives
  and non-exact checkpoint archives
- TRPO upload archives for `rl-stocks-cpu-4f2bbd67c096` and
  `rl-stocks-cpu-5cf97c89f1b7`, which still hold extra retained members
- Tracked source, results, docs and configs needed to reproduce earlier work

No Colab session was allocated. No rewrite, fitting, promotion or orders.
