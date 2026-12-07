# Local cache and regenerable staging cleanup — 2026-12-07

Brought the workspace from ~63–75 GiB down to about **21 GiB**.

## What was removed

1. Regenerable caches and Colab upload/source staging (payloads, `uv-cache`,
   `*-source*` trees, `data-venv`, tool caches).
2. Unique sessions that lived only under `.runtime/*-source*/artifacts/colab/`
   were moved to `artifacts/colab/` before staging deletion.
3. Aggressive pass: regenerable derived validation/training/episode JSON,
   HTML reports, replay buffers, Colab transport archives beside extracted
   trees, intermediate `checkpoint-*.zip` when selected weights existed, and
   `artifacts/public/` GitHub release mirrors.

Exact inventories: [cleanup-summary.json](cleanup-summary.json),
[cleanup-removed.json](cleanup-removed.json),
[cleanup-pass4-removed.json](cleanup-pass4-removed.json).

## Preserved

- `.runtime/usage-ledger.json`, `.runtime/python`
- `.venv`, immutable `data/`, committed `results/`
- Frozen bundles, `best`/`latest`/`model` weights, compact curves/metadata
- Authentication and unrelated user files

No Colab allocation or training ran for this cleanup.
