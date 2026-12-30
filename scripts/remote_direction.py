"""Execute the locked supervised learning worker in the inspected Colab kernel."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import traceback


def main():
    if sys.version_info[:2] != (3, 13) or not os.environ.get("COLAB_RELEASE_TAG"):
        raise RuntimeError("inspect and match Colab Python before classifier setup")
    root = Path("/content/rl-stocks")
    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    root.mkdir(exist_ok=False)
    output = root / "artifacts"
    output.mkdir()
    try:
        with tarfile.open("/content/research-upload.tar.gz") as archive:
            archive.extractall(root, filter="data")
        sys.path[:0] = [str(root / "src"), str(root / "scripts")]
        from remote_trpo_smoke import remaining
        from rl_stocks.runtime.colab.jobs import bootstrap_commands, bootstrap_environment
        env = bootstrap_environment(os.environ, root)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        commands = bootstrap_commands(shutil.which("uv"), root, sys.executable)
        import hashlib
        from rl_stocks.training.supervised.carry_spec import PAYLOAD as CARRY_PAYLOAD
        from rl_stocks.training.supervised.distribution_spec import PAYLOAD as DISTRIBUTION_PAYLOAD
        from rl_stocks.training.supervised.downside_spec import PAYLOAD as RISK_PAYLOAD
        from rl_stocks.training.supervised.payoff_spec import PAYLOAD
        from rl_stocks.training.supervised.horizon_spec import PAYLOAD as HORIZON_PAYLOAD
        from rl_stocks.training.supervised.momentum_spec import PAYLOAD as MOMENTUM_PAYLOAD
        from rl_stocks.training.supervised.panel_spec import PAYLOAD as PANEL_PAYLOAD
        from rl_stocks.training.supervised.peer_spec import PAYLOAD as PEER_PAYLOAD
        from rl_stocks.training.supervised.policy_trees_spec import PAYLOAD as POLICY_PAYLOAD
        from rl_stocks.training.supervised.robust_spec import PAYLOAD as ROBUST_PAYLOAD
        from rl_stocks.training.supervised.sector_leads_spec import PAYLOAD as LEADS_PAYLOAD
        from rl_stocks.training.supervised.session_risk_spec import PAYLOAD as SESSION_RISK_PAYLOAD
        from rl_stocks.training.supervised.swing_spec import PAYLOAD as SWING_PAYLOAD
        from rl_stocks.training.supervised.vix_risk_spec import PAYLOAD as VIX_RISK_PAYLOAD
        with (root / "dataset.json").open("rb") as stream:
            payload = hashlib.file_digest(stream, "sha256").hexdigest()
        worker = {PAYLOAD: "payoff_runner", RISK_PAYLOAD: "downside_runner",
                  DISTRIBUTION_PAYLOAD: "distribution_runner", CARRY_PAYLOAD: "carry_runner",
                  ROBUST_PAYLOAD: "carry_runner", PANEL_PAYLOAD: "carry_runner", PEER_PAYLOAD: "carry_runner",
                  SESSION_RISK_PAYLOAD: "session_risk_runner", VIX_RISK_PAYLOAD: "vix_risk_runner",
                  SWING_PAYLOAD: "carry_runner", POLICY_PAYLOAD: "policy_trees_runner",
                  LEADS_PAYLOAD: "sector_leads_runner",
                  MOMENTUM_PAYLOAD: "carry_runner", HORIZON_PAYLOAD: "carry_runner"}.get(payload, "direction_runner")
        if os.environ.get("RL_PAYOFF_TREES"):
            from rl_stocks.training.supervised.payoff_trees_spec import PROTOCOL
            if os.environ["RL_PAYOFF_TREES"] != PROTOCOL or payload != CARRY_PAYLOAD:
                raise ValueError("verified tree study and original carry payload required")
            worker = "payoff_trees_runner"
        elif os.environ.get("RL_BREADTH_RISK"):
            from rl_stocks.training.supervised.breadth_spec import PROTOCOL
            if os.environ["RL_BREADTH_RISK"] != PROTOCOL or payload != SESSION_RISK_PAYLOAD:
                raise ValueError("verified breadth study and original risk dataset required")
            worker = "breadth_runner"
        elif os.environ.get("RL_SESSION_TREES"):
            from rl_stocks.training.supervised.session_trees_spec import PROTOCOL
            if os.environ["RL_SESSION_TREES"] != PROTOCOL or payload != SESSION_RISK_PAYLOAD:
                raise ValueError("verified tree study and original risk dataset required")
            worker = "session_trees_runner"
        commands[-1] = [str(root / ".venv/bin/python"), "-m",
                        "rl_stocks.training.supervised." + worker]
        if payload == PEER_PAYLOAD:
            commands[-1].append("--peer")
        elif payload == HORIZON_PAYLOAD:
            commands[-1].append("--horizon")
        elif payload == SWING_PAYLOAD:
            commands[-1].append("--swing")
        elif payload == MOMENTUM_PAYLOAD:
            commands[-1].append("--momentum")
        elif payload == ROBUST_PAYLOAD:
            commands[-1].append("--robust")
        elif payload == PANEL_PAYLOAD:
            commands[-1].append("--panel")
        for command in commands:
            with (output / "bootstrap-log.txt").open("a") as log:
                subprocess.run(command, cwd=root, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=remaining(deadline))
    except BaseException:
        (output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        tmp = Path("/content/research-artifacts.partial.tar.gz")
        with tarfile.open(tmp, "w:gz", compresslevel=1) as archive:
            archive.add(output, arcname="artifacts")
        tmp.replace("/content/research-artifacts.tar.gz")
        Path("/content/research-artifacts.ready").touch()


if __name__ == "__main__":
    main()
