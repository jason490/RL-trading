# Research artifacts and retention

## Completed supervised jobs

Run the following from the project root after acceptance and offline replay.
Replace STUDY with the dated directory. The first invocation only audits files.
Review the listed paths and retained model count before requesting deletion.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup results/STUDY/evaluation.json
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup results/STUDY/evaluation.json --remove
```

The command checks the stopped session against the shared ledger, accepted
archive, model hashes and published evaluation. It compares every staged
upload member with its retained dataset, source record or Git blob. It can
remove that session's verified upload, a superseded progress log and
ledger-listed checkpoint archives when each model matches a retained
export and each partial log is a prefix of the final log. Unique or
unexpected checkpoint entries stop removal. Check before removing
the temporary checkout if the ledger uses paths through that checkout. It writes an inventory under
the private runtime directory before deletion and a dated cleanup receipt
afterward. Keep the private inventory if deletion is interrupted. Check
each remaining path and hash before recovery. An existing receipt closes
the operation. See the [downside receipt](../results/downside-risk-2026-12-24/cleanup.json).

## Universe expansion cleanup — 2026-10-17

All seven owned allocations stopped and all six research bundles passed frozen
acceptance before cleanup. After verifying all 13 GitHub asset SHA-256 digests
and sizes, cleanup removed 48 redundant files totaling 413,585,593 logical bytes
(394.43 MiB). Observed free space increased by 413,687,808 bytes. All 146 retained
files were rehashed unchanged, including selected/final weights, explicit 50k
post-update checkpoints, full frozen directories, curves and detailed reports.
Smoke evidence, raw datasets, source manifests, cumulative ledger and session
recovery records remain. Earlier studies and unrelated files were untouched.
See [inventory](../results/universe-expansion-2026-10-17/cleanup.json) and
[release verification](../results/universe-expansion-2026-10-17/release-verification.json).

Research outputs are separated from source code so models can be inspected and
reused without committing large data snapshots or private runtime state.

## What to retain

| Output | Purpose | Publication |
| --- | --- | --- |
| `results/STUDY/` | Declared validation selection, per-seed metrics, inference checks and held-out audit summary | Git |
| `artifacts/public/STUDY/` | Allowlisted model archive, derived charts, catalog and checksums | GitHub release assets |
| Retrieved `artifacts/runs/RUN/` directories | Best and latest weights, metadata, checkpoint scores, detailed reports and final replay buffers | Local; only allowlisted files enter a release |
| Retrieved `artifacts/frozen/BUNDLE_ID/` directories | Exact weights, schemas, normalization, dependency manifests and file checksums | Local and release archive |
| `data/raw/`, `data/sectors/`, `data/datasets/` | Immutable provider snapshots, provenance and reproducible datasets | Local; original provider data is not redistributed in releases |
| `.runtime/usage-ledger.json` | Cumulative metering, attempts, deadlines and cleanup evidence | Private local state; sanitized summary may enter results |
| `.runtime/` session/authentication files | Runtime recovery and existing CLI authentication | Private local state only |

Keep every file in a frozen bundle together. Renaming its content-addressed
directory, adding files, editing normalization, or dropping a dependency
manifest can invalidate inference checks. Preserve the model catalog and the
recorded source revisions even after temporary copies are removed.

Final SAC/TD3 replay files support continued learning. They are distinct from
frozen inference weights, and do not by themselves restore exact environment or
RNG state. A release intentionally excludes replay and original provider bars;
it is not a complete replacement for local research evidence.

## Cleanup order

1. Retrieve the final artifacts before stopping each owned runtime. Verify
   termination and resolve any cleanup failures before deleting recovery data.
2. Verify all required research cells, frozen checksums and deterministic
   save/load predictions. Record failures or interruptions rather than hiding
   them. Preserve the committed validation selection separately from its audit.
3. Publish the allowlisted assets and compare every server-reported SHA-256
   digest with the local files. Keep a local verified copy of the release.
4. Inventory candidate temporary files with paths, sizes and hashes. Confirm
   each retained run still has its selected weights, metadata, normalization,
   dataset identity and reports. Keep final replay buffers when continuation
   remains useful.
5. Remove redundant downloaded `.tar.gz` copies, intermediate checkpoint weights,
   duplicate checkpoint replay files, and incomplete transient outputs only
   after their retained replacements are verified. Preserve final run outputs
   and required evidence referenced by the documentation.
6. Recheck retained bundles, source status and the runtime ledger. Record the
   removed file count and measured space recovered in the study results.

Do not use a blanket deletion of `artifacts/`, `data/` or `.runtime/`. A usage
ledger must survive retries and hardware changes. Do not follow symlinks into
another workspace or remove unrelated user files. Cache cleanup must preserve
the active Python environment, interpreter and installed official Colab CLI.

## Opening reports and models later

Download the release assets and verify `SHA256SUMS` before extraction. Open
the index in `validation-reports.tar.gz` for checkpoint-selected validation
simulations (extract it with its `validation/` folder) and `test.html`
for the separate held-out audit. The reports contain derived equity and metrics;
they do not include the raw provider feed or imply a single investable portfolio.

Use the full frozen bundle with the matching feature schema and feed described
in [inference](inference.md). For exact data reconstruction and further research,
retain the local immutable dataset snapshots and the hash-locked dependencies.
See [releases](releases.md), [verification](verification.md) and
[Colab recovery](colab.md) for publication evidence and runtime status.

## Indicator follow-up cleanup

The completed 2026-10-16 indicator release has 14 GitHub assets whose server
SHA-256 digests and sizes match local copies. Only after that verification,
cleanup removed 37 temporary/duplicate files totaling 1,942,764,002 logical bytes
(about 1.81 GiB). Observed free space increased by 1,942,892,544 bytes. All nine
new frozen policies, 27 post-update milestone weights, best/latest weights,
final replay buffers, compact curves and detailed validation outputs were kept;
144 retained files were rehashed after cleanup. The unique interrupted-attempt
checkpoint, immutable data and cumulative ledger/recovery records remain. Earlier
study artifacts were untouched. See the tracked [cleanup record](../results/indicator-followup-2026-10-16/cleanup.json)
and [release verification](../results/indicator-followup-2026-10-16/release-verification.json).

## Algorithm stability cleanup

The completed nine-cell algorithm/memory release has 13 assets with verified
server SHA-256 digests and sizes. Cleanup then removed 44 duplicate/temporary
files totaling 678,561,987 logical bytes (about 647 MiB), including final transfer
archives, rolling checkpoint duplicates and isolated owned upload payloads.
Observed free space increased by 678,645,760 bytes. All 129 retained files were
rehashed: nine frozen bundles, best/latest weights, nine explicit 100k milestone
models, final SAC replay buffers, curves and detailed validation remain. Smoke
outputs and unique failed-preflight checkpoints, datasets, cumulative ledger and
recovery records were preserved. Earlier studies were untouched. See
[cleanup](../results/algorithm-stability-2026-10-16/cleanup.json) and
[release verification](../results/algorithm-stability-2026-10-16/release-verification.json).

## Initialization-study cleanup — 2026-10-19

All 12 owned sessions stopped before cleanup. Seventeen GitHub assets passed
server SHA-256/size checks. Each final download archive matched its extracted
file set byte-for-byte. Cleanup then removed 52 task-owned upload/download/source
archives and ready markers, including duplicate compressed publication assets:
642,046,525 logical bytes (612.30 MiB). All 228 retained files were rehashed
before and after deletion with no changes. Selected/final/intermediate weights,
frozen bundles, full reports, compact curves, source export, raw data and the
project ledger remain. Authentication/configuration and unrelated studies were
preserved. The release can recover the removed public compressed assets.

Exact paths and before/after evidence are in
[cleanup.json](../results/action-initialization-2026-10-19/cleanup.json); server
asset receipts are in
[release-verification.json](../results/action-initialization-2026-10-19/release-verification.json).
No cleanup failure or unresolved owned session remains.

## Causal-sampling study cleanup — 2026-10-19

All eight owned sessions stopped, and 17 published assets passed GitHub server
SHA-256/size checks. All final archives matched their extracted file sets.
Cleanup removed 36 owned upload/download/source archives, ready markers and
redundant public compressed copies: 537,871,153 logical bytes (512.95 MiB).
All 160 retained artifact hashes are unchanged. Raw snapshots, selected/final
weights, frozen bundles, full reports, curves, source export and the shared
ledger remain; authentication, unrelated studies and user files were preserved.
No unresolved ownership or cleanup failure remains. Exact paths and hashes are
in [cleanup evidence](../results/causal-sampling-2026-10-19/cleanup.json) and
[server receipts](../results/causal-sampling-2026-10-19/release-verification.json).

## Reward-objective study cleanup — 2026-10-20

Four owned CPU sessions stopped; all13 release assets passed server SHA-256/size
checks. Final archives matched all extracted files and upload payloads matched
preserved source/data/plans before removal. Cleanup removed15 duplicates totaling
124,682,332 logical bytes (118.91MiB), with272 retained hashes unchanged. Three
earlier snapshot archives differed from final extraction and remain. Original
models, full reports, curves, source export, datasets and shared ledger remain.
See [cleanup](../results/reward-objectives-2026-10-20/cleanup.json) and
[release receipts](../results/reward-objectives-2026-10-20/release-verification.json).

## Trend-context study cleanup — 2026-10-20

All6 owned CPU sessions stopped and14 release assets passed server SHA-256/size
verification. Final archives matched extracted files; payloads matched preserved
source/data/plans. Cleanup removed21 proven duplicates totaling196,449,793 logical
bytes (187.35MiB), with316 retained hashes unchanged. Six earlier snapshots were
kept because they are not byte-identical to final output. Original models, full
reports/curves, source export, raw snapshot,3 datasets and ledger remain.
[Cleanup](../results/trend-context-2026-10-20/cleanup.json),
[server receipts](../results/trend-context-2026-10-20/release-verification.json).

## Supervised feasibility cleanup — 2026-10-20

One owned CPU session stopped;12 forecast-only release assets passed server
SHA-256/size checks. Final transfers matched all extracted files, upload payloads
matched retained source/data/plans, and6 staged model copies matched the frozen
bundle. Cleanup removed11 duplicates (10,857,969 logical bytes;10.36MiB), with233
retained hashes unchanged. Unique snapshots, probe predictions, fit logs, prepared
data, source export and ledger remain. [Cleanup](../results/supervised-signal-2026-10-20/cleanup.json),
[server receipts](../results/supervised-signal-2026-10-20/release-verification.json).

## Cash-choice publication cleanup — 2026-10-22

All15 server asset sizes/digests verified before removing two duplicate publication archives totaling58,832,238 bytes. All249 retained hashes unchanged; original transports, complete model/frozen/checkpoint/report/counter evidence, source/failure archives, immutable dataset and ledger retained. Post-cleanup strict summary reproduces byte for byte. All12 owned sessions stopped. [Inventory](../results/recurrent-cash-2026-10-22/cleanup.json), [reproduction](../results/recurrent-cash-2026-10-22/reproduction.json).

Recurrent fitted-period charts published: [release](https://github.com/jason490/RL-trading/releases/tag/recurrent-fit-2026-10-22), six server sizes/digests verified,6,722,998 duplicate bytes removed and30 retained hashes unchanged. Original complete paths retained, no model duplication or new Colab charge. [Evidence](../results/recurrent-fit-2026-10-22/README.md).


Capacity publication verified:15 GitHub assets match server sizes/SHA-256,
four accepted model bundles and interactive reports retained. Only two duplicate
publication archives removed (45,880,597 bytes),142 retained hashes unchanged.
Original transports/source/data/models/checkpoints/ledger/plan.html preserved.
All four sessions stopped; project38.60166524 unchanged. Fixed family closed.
[Release](https://github.com/jason490/RL-trading/releases/tag/recurrent-capacity-2026-10-22).


Training-history publication verified:17 GitHub asset sizes/digests match, four
frozen bundles and interactive reports public. Only two duplicate publication
archives removed (35,931,249 bytes),148 retained hashes unchanged. Original
transports/models/source/both datasets/ledger/plan.html retained. All four sessions
stopped, project38.68329334 unchanged. Fixed family closed.
[Release](https://github.com/jason490/RL-trading/releases/tag/training-history-2026-10-23).


History-model fitted-period charts published:7 server assets verified,104 equity
plots on four pages, no model duplication or raw bars. Duplicate chart archive
removed (3,373,270 bytes),19 retained hashes unchanged; full paths retained. No
additional Colab units; project38.68329334 unchanged.
[Release](https://github.com/jason490/RL-trading/releases/tag/history-fit-2026-10-23).


Recurrent L2 publication complete:16 server assets verified, four model bundles
and interactive reports public. Only two duplicate archives removed (35,744,305
bytes),145 retained hashes unchanged; original source/data/models/checkpoints/
ledger/plan.html preserved. Strict summary reproduces byte for byte from retained
transports with actual models/Adam/coupling restored. All four sessions stopped;
project38.74617914 unchanged. Fixed L2 family closed.
[Release](https://github.com/jason490/RL-trading/releases/tag/recurrent-regularization-2026-10-23).


Distributional-critic publication/cleanup verified:12 GitHub release asset hashes
and sizes match;18 duplicate transports/upload payloads removed (520,262,328
bytes),191 retained files rehashed at cleanup. All models/replay/checkpoints,
source/data, curves and owned recovery records retained. Subsequent README
publication update is explicitly recorded in cleanup evidence. Six owned sessions
stopped, zero assignments; no additional units or training. Fixed critic study
failed and remains closed; next work is bounded saved-policy/execution sensitivity
diagnosis, not extension or promotion. Release:
https://github.com/jason490/RL-trading/releases/tag/distributional-critics-2026-10-24

## VIX context cleanup — 2026-10-25

After six owned shutdowns, actual learned/frozen/accounting acceptance and14
server-verified release assets, cleanup removed13 exact duplicates totaling
440,329,736 logical bytes (419.93MiB). Every transfer archive member was checked
against retained source/data/extraction files before deletion. All six checkpoint
snapshots differed from the completed extractions and were retained, preserving
potentially unique weights/reports rather than assuming snapshots were duplicates.
489 protected files rehashed unchanged, including models, reports, immutable
context/datasets, source code, initializers, original ledger and recovery records.
[Inventory](../results/vix-context-2026-10-25/cleanup.json) records exact paths,
hashes, preserved snapshots and free-space observation. No recovery is required.


### GAE trace publication and cleanup

[Research release](https://github.com/jason490/RL-trading/releases/tag/gae-traces-2026-10-25):
14 server asset hashes/sizes verified; four frozen bundles,208 actual rollout
arrays and interactive curves retained. Exact-member cleanup removed nine
confirmed duplicates (290,074,611 bytes/276.64MiB). All1,002 protected files remain
unchanged; all four differing checkpoint snapshots, intermediate weights, source,
data, arrays and original ledger remain. All four owned sessions stopped; no
recovery needed. [Inventory](../results/gae-traces-2026-10-25/cleanup.json).
Fixed trace family failed and remains closed; broader objective remains unmet.


## Treasury context cleanup — 2026-10-26

All seven owned CPU allocations were stopped before cleanup. Fourteen published
asset sizes/server SHA256 digests match local files. Member-level retained-copy
proofs permitted deletion of13 exact duplicates,413,070,892 logical bytes
(393.94MiB); observed free space increased413,110,272 bytes.938 protected files
rehash unchanged. Six differing checkpoint snapshots and the first failure archive
remain. All selected/final weights, six frozen bundles, initializers, reports,
source, raw Treasury data, datasets and original ledger stay retained.

Strict report/archive/model restoration reruns after cleanup produce the identical
canonical summary, including historical-control reproduction, full/masked paths
and234 full-screen frozen predictions. A temporary rerender is removed while the
verified public comparison HTML remains. The result README's subsequent cleanup
link update is separately hashed as documentation, not a model/data mutation.
[Inventory](../results/treasury-context-2026-10-26/cleanup.json),
[post-cleanup verification](../results/treasury-context-2026-10-26/post-cleanup-verification.json),
[research release](https://github.com/jason490/RL-trading/releases/tag/treasury-context-2026-10-26).


## Numerical diagnostic staging cleanup — 2026-10-27

Removed three task-owned staging duplicates totaling88,340,415 logical bytes
(84.25MiB): two Git-export tar files and a duplicate source-comparison output.
Every source-archive regular file was verified byte-identical to its retained
immutable source directory, with matching captured Git revision. The temporary
comparison was semantically identical to the committed result. This cleanup
removes staging copies rather than research model/data evidence.

3,342 protected retained files were rehashed unchanged, including the original
ledger, stop marker, diagnostic checkpoint, accepted smoke models/replays and
immutable diagnostic input. No model, replay, dataset or research checkpoint
was deleted. Both source directories remain, all owned sessions are stopped,
and budget history is intact. [Inventory](../results/sac-first-update-2026-10-27/temporary-cleanup.json).


Numerical diagnostic completion cleanup also removed its8,476,321-byte owned
upload staging payload after verifying all members against retained immutable
source/config/input copies.702 retained files, original ledger/stop/claim and
actual diagnostic artifacts were rehashed unchanged. The final result transport
and all model/state/batch/RNG evidence remain. See
[completion cleanup](../results/sac-first-update-2026-10-27/cleanup.json).


Recurrent SAC learned smoke (2026-10-27): retained initial/final recurrent/native
checkpoints, native moments, training input, all four target-equation NPZ files,
loss-row identities, prediction records and final transport. Verified duplicate
upload cleanup removed8,531,570 bytes;1,851 protected files unchanged. Owned
sessionrl-stocks-cpu-349d406bc473 stopped/verified. See
[actual evidence](../results/recurrent-offpolicy-2026-10-27/README.md).


Actual recurrent environment smoke (2026-10-27): initial/warmup/final model and
Adam checkpoints, immutable cached view, both full checkpoint reports, selected/
final visual reports and JSONL/CSV/HTML curves retained. Verified8,352,207-byte
upload duplicate removed with1,908 protected files unchanged. Owned session
rl-stocks-cpu-7100dc6978f6 stopped/verified; original stop/claims preserved.
[Evidence](../results/recurrent-offpolicy-2026-10-27/README.md).

## Source-code cleanup — 2026-11-08

Five duplicated report-loader bodies were consolidated into
`reporting/retained_reports.py`; historical report commands remain available.
Generated Python cache files are excluded from the standard Colab source upload
builders. Removed664 local pyc/pyo files (4,291,513 bytes), with source, budget
ledger and plan.html hashes unchanged by deletion. No research evidence or
recovery tools were removed. [Inventory and checks](../results/code-cleanup-2026-11-08/README.md).

## Post-rewrite unused-file cleanup — 2026-12-30

After documenting the rewrite commands, cleanup removed unused tracked
`improve.md`. `plan.md`, `plan.html`, historical study scripts, closed-study
results, the original dataset, the usage ledger, the frozen forward
checkout, unique models and `.runtime` recovery records remain.
[Inventory](../results/post-rewrite-docs-2026-12-30/cleanup.json).

## Pre-rewrite cleanup — 2026-12-30

Before a later structural rewrite, cleanup promoted six unique December 30
Colab sessions from temporary source checkouts into `artifacts/colab/`,
then removed seven verified staging worktrees, seven duplicate upload
archives, regenerable caches and empty leftover artifact directories.
Observed free space increased by 1,623,347,200 bytes. Datasets, frozen
bundles, the usage ledger, the forward checkout, unique models, compact
curves, acceptance archives and non-exact checkpoint archives remain.
[Inventory](../results/pre-rewrite-cleanup-2026-12-30/cleanup-summary.json).
