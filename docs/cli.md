# Unified CLI and rewrite platform

The installed `rl-stocks` command is the current entry point. After the
editable install in [setup](setup.md), run it from the repository root:

```bash
.venv/bin/rl-stocks --help
```

If the console script is not installed, the same commands work as:

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.cli --help
```

The previous module entry remains available:

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.local --help
```

Closed-study module commands in the category guides still work. Compatibility
shims re-export the moved modules from their original import paths. The
[research loop](research-loop.md) keeps the same screening, seed and
retired-test rules. See [architecture](architecture.md) and
[structural preparation](structural-prep.md).

## Commands

| Command | Purpose |
| --- | --- |
| `ingest` | Download or generate a content-addressed snapshot |
| `ingest-sectors` | Retrieve sector metadata for a declared universe |
| `dataset` | Build a chronological `dataset.json` from a snapshot |
| `train` | Local PPO/SAC/TD3 smoke or long training |
| `compare` | Compare saved run metadata |
| `build-panel` | Write a derived panel cache from an existing dataset |
| `backtest` | Always-long versus matched holding on train or validation |
| `diagnose` | Print the freeze identity and the latest statistics header |
| `shadow` | Verify the frozen forward checkout without mutating it |

`ingest`, `ingest-sectors`, `dataset`, `train` and `compare` keep the same
arguments as `rl_stocks.runtime.local`. Colab training still uses the
budget-controlled runner in [Colab](colab.md). Fitting still requires an
owned Colab CPU worker.

## Getting-started path

```bash
.venv/bin/rl-stocks ingest \
  --provider yahoo --start 2010-01-01 --end 2024-01-01 --full-range

.venv/bin/rl-stocks dataset \
  data/raw/SNAPSHOT_HASH --development-only
```

Replace `SNAPSHOT_HASH` with the directory printed by ingestion. Training
ends in 2020; validation covers 2021–2023. Keep retired 2024+ history out
of ongoing tuning. See [datasets](datasets.md).

## Derived panel cache

Closed studies still read the original `dataset.json`. `build-panel`
writes a derived cache under gitignored `data/panels/<sha>/`:

```bash
.venv/bin/rl-stocks build-panel \
  data/datasets/cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b
```

The cache contains `manifest.json`, `bars.parquet`, `prices.npy`,
`features.npy`, `masks.npy` and `cash_rate.npy`. `cash_rate` is unused
zeros. Sessions on or after 2024-01-01 are rejected. The original dataset
identity stays
`cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b`.
See [datasets](datasets.md#derived-panel-cache).

## Always-long diagnostic

```bash
.venv/bin/rl-stocks backtest \
  data/datasets/DATASET_HASH --split train
```

`--split` accepts `train` or `validation`. `test` is rejected. The command
replays the default simulator with a constant long action through
`PortfolioKernel` and prints mean always-long and holding returns. It does
not train, open retired bars or promote a model.

## Freeze and forward checks

```bash
.venv/bin/rl-stocks diagnose
.venv/bin/rl-stocks shadow
```

`diagnose` verifies the structural freeze and prints the first lines of
[latest statistics](../results/latest.md). `shadow` checks that
`.runtime/forward-source-dec30` is clean at
`8e2f96de13c120d7ab5cd063f250789ceb0be78b` and that
`results/forward-shadow-2026-12-30/registration.json` is present. It does
not start a campaign, collect bars or submit orders. Campaign commands
remain in [shadow inference](shadow-inference.md).

## Platform wrappers

These wrappers keep the frozen simulator, original dataset identity and
current feature values:

```python
from rl_stocks.features.pipeline import FeaturePipeline
from rl_stocks.portfolio.kernel import PortfolioKernel
from rl_stocks.portfolio.gym_env import PortfolioTradingEnv
from rl_stocks.data.panel_store import build_panel, read_panel
```

`FeaturePipeline.transform(bars)` calls the current `assemble()` families.
`PortfolioKernel.advance(...)` calls the frozen single-name simulator.
`PortfolioTradingEnv` keeps the existing `TradingEnv` action and holding
contract and exposes `kernel.simulator`. Multi-asset execution, volatility
targeting, a rebalance deadband, T-bill cash and DPO stay out of scope.

The default feature set is recorded in
[`configs/feature_sets/daily_indicators_v1.json`](../configs/feature_sets/daily_indicators_v1.json).
The rewrite manifest is
[`configs/manifests/structural_rewrite.json`](../configs/manifests/structural_rewrite.json).
