from pathlib import Path
import os
import subprocess
import sys

import pytest

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.drawdown_exposure_spec import PROTOCOL, protocol
from rl_stocks.reporting.drawdown_exposure import ARMS, LABELS
from rl_stocks.runtime.colab.drawdown_exposure import required_files, runtime, verify


def test_runtime_keeps_the_frozen_protocol_and_default_simulator():
    spec = runtime()
    study = protocol()
    assert spec["protocol"] == PROTOCOL
    assert spec["dataset"] == study["dataset"]
    assert spec["automatic_retry"] is False
    assert spec["timeout_seconds"] == 3600
    assert spec["claim"] == ".runtime/drawdown-exposure-v1-claim.json"
    assert SimulationConfig().max_holding == 20


def test_protocol_import_does_not_load_the_training_environment():
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys; from rl_stocks.evaluation.drawdown_exposure_spec import PROTOCOL, protocol; "
         "protocol(); "
         "assert PROTOCOL; "
         "assert 'stable_baselines3' not in sys.modules; "
         "assert 'rl_stocks.evaluation.drawdown_exposure' not in sys.modules"],
        check=False, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "src"})
    assert probe.returncode == 0, probe.stderr


def test_required_inputs_are_regular_files():
    files = required_files()
    assert files and all(path.is_file() and not path.is_symlink() for path in files)


def test_worker_rejects_a_dirty_evaluation(tmp_path):
    folder = Path(tmp_path)
    (folder / "evaluation.json").write_text("{}")
    (folder / "completion.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        verify(folder, {}, {"revision": "a" * 40, "dirty": " M file"}, "hash")


def test_report_labels_cover_every_declared_arm():
    assert set(LABELS) == set(ARMS)
    assert set(ARMS) == {"holding", "always_long", "control", "candidate", "diagnostic"}
