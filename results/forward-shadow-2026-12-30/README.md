# Frozen forward comparison · December 30, 2026

The [registration](registration.json) was made on **December 30 at
01:37:22 UTC**, before that session opened. It preserves all nine frozen
PPO and SAC bundles, 26 tradable symbols, 11 context ETFs, simulation costs,
the 126-settlement horizon and the review rule from the
[October campaign](../forward-shadow-2026-10-16/README.md). The Git revision,
implementation fingerprint and two time boundaries changed. All three
predecessor journals were empty and remain archived.

This legacy comparison observes an already specified set of policies.
It cannot confirm the recent ridge models, select replacements, authorize
orders or substitute for a new prospective study of a qualifying candidate.

## Registration checks

* [Software acceptance](software-acceptance.json) matched the November 30,
  2023 validation row across all 234 model and symbol combinations.
  The maximum feature difference was zero. Frozen action hashes and
  normalization matched the pre-registration check.
* [Initial status](initial-status.json) records zero decisions and zero
  settlements. The first eligible collection is December 30 at 21:15 UTC.
  The earliest possible simulated execution is December 31 at 14:30 UTC,
  and its outcome can only be recorded after that session closes.
* A read-only warmup check failed. Yahoo supplied 68 daily rows per
  symbol but the last row, December 29, lacked a closing price for every
  required symbol. Independent window checks on SPY and AAPL confirmed it.
  The raw diagnostic and all failed registrations were preserved locally.
  No imputation, provider substitution or scored backfill was used.
* The locked version passed 45 focused tests. The journal checks the pending
  action against its original record, stops issuing signals at the horizon,
  and reports separate stock and ETF returns and reconciled short P&L.
  Returns remain unavailable until the first settlement.

## Operation

Follow the [shadow runbook](../../docs/shadow-inference.md). Keep the
frozen implementation separate from ongoing research. From the primary
checkout on the original host, use the following commands once a new
completed session is available. The source checkout can be recreated
using the recorded commit if absent.

```bash
ROOT=$(pwd -P)
SOURCE="$ROOT/.runtime/forward-source-dec30"
CAMPAIGN="$ROOT/artifacts/shadow/1478c34c2da3a8de083990cf3bdc66dc4a999f47e4c9435860f9e149a8341aab"
REV=8e2f96de13c120d7ab5cd063f250789ceb0be78b
test -d "$SOURCE" || git worktree add --detach "$SOURCE" "$REV"
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$REV" &&
test -z "$(git -C "$SOURCE" status --porcelain)" &&
PYTHONPATH="$SOURCE/src" XDG_CACHE_HOME="$ROOT/.runtime/shadow-cache" \
  "$ROOT/.venv/bin/python" -B -m rl_stocks.runtime.shadow run "$CAMPAIGN" \
  --once --receipts "$ROOT/data/shadow"
```

Keep the receipts, journal, protocol and failure files private. Only the
compact evidence here belongs in Git. This is local frozen inference,
with no Colab units or broker orders. No persistent service was installed.
