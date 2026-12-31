"""Run an open-hold ridge screen in the inspected Colab kernel."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import traceback


def main():
    if sys.version_info[:2] != (3, 13) or not os.environ.get("COLAB_RELEASE_TAG"):
        raise RuntimeError("inspect and match Colab Python before short-permission setup")
    leave_long = os.environ.get("RL_OPEN_HOLD_STUDY") == "leave-long"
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
        commands[-1] = [str(root / ".venv/bin/python"), "-m",
                        "rl_stocks.evaluation.leave_long" if leave_long else "rl_stocks.evaluation.short_permission"]
        for command in commands:
            with (output / "bootstrap-log.txt").open("a") as log:
                subprocess.run(command, cwd=root, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=remaining(deadline))
        if leave_long:
            from rl_stocks.evaluation.leave_long_spec import OUTPUT, PROTOCOL, protocol
        else:
            from rl_stocks.evaluation.short_permission_spec import OUTPUT, PROTOCOL, protocol
        evaluation = OUTPUT / "evaluation.json"
        target = output / "evaluation.json"
        target.write_bytes(evaluation.read_bytes())
        from rl_stocks.core.contracts import canonical
        from rl_stocks.core.provenance import repository_state, source_identity
        from rl_stocks.inference.bundle import checksum
        source = repository_state(root)
        completion = {
            "schema": "leave-long-completion-v1" if leave_long else "short-permission-completion-v1",
            "python": list(sys.version_info[:3]),
            "source": source,
            "source_hash": source_identity(),
            "protocol": PROTOCOL,
            "dataset": protocol()["dataset"],
            "execution": "Colab CPU",
            "training_performed": True,
            "development_evaluated": True,
            "retired_test_access": False,
            "files": {"evaluation.json": checksum(target)},
        }
        (output / "completion.json").write_bytes(canonical(completion))
    except BaseException:
        (output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        tmp = Path("/content/research-artifacts.partial.tar.gz")
        with tarfile.open(tmp, "w:gz", compresslevel=1) as archive:
            archive.add(output, arcname="artifacts", recursive=False)
            for name in ("bootstrap-log.txt", "completion.json", "evaluation.json", "failure.txt"):
                path = output / name
                if path.is_file():
                    archive.add(path, arcname="artifacts/" + name, recursive=False)
        tmp.replace("/content/research-artifacts.tar.gz")
        Path("/content/research-artifacts.ready").touch()


if __name__ == "__main__":
    main()
