# Local cache and regenerable staging cleanup — 2026-12-07

Removed regenerable caches, completed-session upload payloads, Colab source
staging trees, and transport archives whose substantial members were already
present under `retrieved/`. Unique Colab sessions that lived only under
`.runtime/*-source*/artifacts/colab/` were moved to `artifacts/colab/` first.

## Recovered space

See [cleanup-summary.json](cleanup-summary.json) for totals. Logical removals
are about 8.5 GiB across caches, payloads, source staging, a secondary
`data-venv`, and exact-covered transport archives.

## Preserved

- `.runtime/usage-ledger.json` and `.runtime/python`
- `.venv`, `data/`, committed `results/`
- Research artifacts under `artifacts/` that are not verified transport
  duplicates, including non-exact `checkpoint.tar.gz` snapshots whose
  weights/reports differ from `retrieved/`
- Authentication and unrelated user files

## Not deleted

Checkpoint archives that still differ from `retrieved/` in model or report
members (beyond ephemeral `bootstrap-log.txt`) remain. Immutable provider
datasets under `data/` were not touched.

No Colab allocation or training ran for this cleanup.
