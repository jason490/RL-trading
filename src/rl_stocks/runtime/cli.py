"""Unified rl-stocks CLI. Existing local commands stay available."""

import argparse
from datetime import date
import json
from pathlib import Path
import subprocess
import sys

from rl_stocks.core.contracts import Request

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL_DATASET = "cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b"
FORWARD_CHECKOUT = ROOT / ".runtime/forward-source-dec30"
FORWARD_REVISION = "8e2f96de13c120d7ab5cd063f250789ceb0be78b"


def _add_legacy_commands(sub):
    ingest = sub.add_parser("ingest")
    ingest.add_argument("--provider", choices=["synthetic", "files", "yahoo", "alpaca"], default="synthetic")
    ingest.add_argument("--file")
    ingest.add_argument("--feed", choices=["iex", "sip"], default="iex")
    ingest.add_argument("--output", default="data/raw")
    ingest.add_argument("--seed", type=int, default=11)
    ingest.add_argument("--universe")
    ingest.add_argument("--full-range", action="store_true", help="One resumable history request per symbol")
    ingest.add_argument("--start", type=date.fromisoformat, default=Request.start,
                        help="Inclusive history start (YYYY-MM-DD)")
    ingest.add_argument("--end", type=date.fromisoformat, default=Request.end,
                        help="Exclusive history end (YYYY-MM-DD)")
    ingest.add_argument("--continue-on-error", action="store_true",
                        help="Record failed provider requests and keep collecting; quality gates still apply")
    sectors = sub.add_parser("ingest-sectors")
    sectors.add_argument("--universe", required=True)
    sectors.add_argument("--output", default="data/sectors")
    generate = sub.add_parser("dataset")
    generate.add_argument("snapshot")
    generate.add_argument("--output", default="data/datasets")
    generate.add_argument("--weekly", action="store_true")
    generate.add_argument("--allow-unverified", action="store_true")
    generate.add_argument("--supply-demand", nargs="+", choices=["d1", "w1"], default=[])
    generate.add_argument("--zone-config", help="Versioned supply/demand JSON; defaults are built in")
    generate.add_argument("--universe")
    generate.add_argument("--sector-rotation", action="store_true")
    generate.add_argument("--sectors", help="Content-addressed sector snapshot directory")
    generate.add_argument("--sector-labels", action="store_true",
                          help="Requires audited training-era issuer classifications")
    generate.add_argument("--coverage-scope", choices=["snapshot", "universe"], default="snapshot")
    generate.add_argument("--trend-context", choices=["none", "matched_baseline", "masked", "full"],
                          default="none")
    generate.add_argument("--session-context", choices=["none", "masked", "full"], default="none")
    generate.add_argument("--development-only", action="store_true",
                          help="Build train/validation only; exclude test")
    generate.add_argument("--evaluation-symbols", nargs="+", help="Explicit common validation/test panel")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("dataset")
    train_parser.add_argument("--algorithm", choices=["ppo", "sac", "td3", "recurrent_ppo"], required=True)
    train_parser.add_argument("--seed", type=int, default=11)
    train_parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    train_parser.add_argument("--steps", type=int)
    train_parser.add_argument("--long", action="store_true")
    train_parser.add_argument("--final-test", action="store_true")
    train_parser.add_argument("--output", default="artifacts")
    comparison = sub.add_parser("compare")
    comparison.add_argument("runs", nargs="?", default="artifacts/runs")
    comparison.add_argument("--output", default="artifacts/comparison.html")


def build_panel_command(dataset, output):
    from rl_stocks.data.panel_store import build_panel
    print(build_panel(dataset, output))


def backtest_command(dataset, split):
    from rl_stocks.core.contracts import Bar, UNIVERSE
    from rl_stocks.data.generation.datasets import read_dataset
    from rl_stocks.environment.execution.simulator import SimulationConfig
    from rl_stocks.evaluation.metrics import metrics
    from rl_stocks.evaluation.runner import baselines
    from rl_stocks.portfolio.kernel import PortfolioKernel

    if split == "test":
        raise ValueError("retired test split stays closed")
    data = read_dataset(dataset)
    config = SimulationConfig()
    nets, holds = [], []
    for episode in data["episodes"].values():
        if episode["split"] != split:
            continue
        if any(bar["session"] >= "2024-01-01" for bar in episode["bars"]):
            raise ValueError("retired 2024+ bars stay closed")
        kernel = PortfolioKernel(config)
        bars = [Bar(**bar) for bar in episode["bars"]]
        rows = []
        for previous, bar, atr in zip(bars, bars[1:], episode["atr"]):
            rows.append(kernel.advance((1.0, 1.0, 1.0, 1.0), previous, bar, atr))
        held = baselines(episode, config)["buy_hold"]["metrics"]["net_return"]
        nets.append(metrics(rows, kernel.portfolio.events)["net_return"])
        holds.append(held)
    if not nets:
        raise ValueError("no episodes for requested split")
    print(json.dumps({
        "split": split,
        "episodes": len(nets),
        "always_long": 100 * sum(nets) / len(nets),
        "holding": 100 * sum(holds) / len(holds),
        "universe_etfs": list(UNIVERSE),
        "training_performed": False,
        "retired_test_access": False,
    }, sort_keys=True))


def diagnose_command():
    from rl_stocks.evaluation.structural_prep import verify_freeze
    spec = verify_freeze()
    latest = (ROOT / "results/latest.md").read_text().splitlines()[0:8]
    print(json.dumps({
        "freeze": spec["schema"],
        "dataset": spec["dataset"]["hash"],
        "simulator_max_holding": spec["simulator"]["max_holding"],
        "retired_test_closed": spec["research_protocol"]["retired_test_closed"],
        "latest": latest,
        "training_performed": False,
    }, indent=2))


def shadow_command():
    if not FORWARD_CHECKOUT.is_dir():
        raise ValueError("frozen forward checkout is missing")
    revision = subprocess.run(
        ["git", "-C", str(FORWARD_CHECKOUT), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(FORWARD_CHECKOUT), "status", "--porcelain"],
        check=True, capture_output=True, text=True).stdout.strip()
    registration = ROOT / "results/forward-shadow-2026-12-30/registration.json"
    if revision != FORWARD_REVISION or dirty or not registration.is_file():
        raise ValueError("frozen forward registration required")
    print(json.dumps({
        "checkout": str(FORWARD_CHECKOUT),
        "revision": revision,
        "dirty": False,
        "registration": str(registration.relative_to(ROOT)),
        "mutated": False,
        "orders": False,
    }, sort_keys=True))


LEGACY = {"ingest", "ingest-sectors", "dataset", "train", "compare"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in LEGACY:
        from rl_stocks.runtime.local import main as local_main
        sys.argv = ["rl-stocks", *argv]
        local_main()
        return
    parser = argparse.ArgumentParser(prog="rl-stocks")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_legacy_commands(sub)
    panel = sub.add_parser("build-panel")
    panel.add_argument("dataset")
    panel.add_argument("--output", default="data/panels")
    backtest = sub.add_parser("backtest")
    backtest.add_argument("dataset")
    backtest.add_argument("--split", choices=["train", "validation", "test"], default="train")
    sub.add_parser("diagnose")
    sub.add_parser("shadow")
    args = parser.parse_args(argv)
    if args.command == "build-panel":
        build_panel_command(args.dataset, args.output)
    elif args.command == "backtest":
        backtest_command(args.dataset, args.split)
    elif args.command == "diagnose":
        diagnose_command()
    elif args.command == "shadow":
        shadow_command()
    else:
        parser.error("unknown command")


if __name__ == "__main__":
    main()
