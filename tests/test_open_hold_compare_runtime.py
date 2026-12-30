from pathlib import Path

import pytest

from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.evaluation.open_hold_compare import PROTOCOL, protocol
from rl_stocks.runtime.colab.open_hold_compare import required_files, runtime, verify


def test_runtime_keeps_the_frozen_protocol_and_default_simulator():
    spec = runtime()
    study = protocol()
    assert spec["protocol"] == PROTOCOL
    assert spec["dataset"] == study["dataset"]
    assert spec["automatic_retry"] is False
    assert spec["timeout_seconds"] == 3600
    assert spec["claim"] == ".runtime/open-hold-compare-v2-claim.json"
    assert SimulationConfig().max_holding == 20


def test_required_inputs_are_regular_files():
    files = required_files()
    assert files and all(path.is_file() and not path.is_symlink() for path in files)


def test_worker_rejects_a_dirty_evaluation(tmp_path):
    folder = Path(tmp_path)
    (folder / "evaluation.json").write_text("{}")
    (folder / "completion.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        verify(folder, {}, {"revision": "a" * 40, "dirty": " M file"}, "hash")
