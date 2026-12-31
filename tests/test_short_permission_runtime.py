from pathlib import Path
import os
import subprocess
import sys

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.short_permission_spec import PROTOCOL, protocol
from rl_stocks.reporting.short_permission import ARMS, LABELS
from rl_stocks.runtime.colab.short_permission import required_files, runtime, verify


def test_runtime_keeps_the_frozen_protocol_and_default_simulator():
    spec = runtime()
    study = protocol()
    assert spec["protocol"] == PROTOCOL
    assert spec["dataset"] == study["dataset"]
    assert spec["automatic_retry"] is False
    assert spec["timeout_seconds"] == 3600
    assert spec["claim"] == ".runtime/short-permission-v1-claim.json"
    assert SimulationConfig().max_holding == 20


def test_protocol_import_does_not_load_the_training_environment():
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys; from rl_stocks.evaluation.short_permission_spec import PROTOCOL, protocol; "
         "protocol(); "
         "assert PROTOCOL; "
         "assert 'stable_baselines3' not in sys.modules; "
         "assert 'rl_stocks.evaluation.short_permission' not in sys.modules"],
        check=False, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "src"})
    assert probe.returncode == 0, probe.stderr


def test_required_inputs_are_regular_files():
    files = required_files()
    assert files and all(path.is_file() and not path.is_symlink() for path in files)


def test_reporting_labels_cover_every_arm():
    assert set(LABELS) == set(ARMS)
    source = Path("src/rl_stocks/evaluation/short_permission.py").read_text()
    assert "require_colab_cpu" in source
    assert "2026" not in source
