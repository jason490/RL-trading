from pathlib import Path

import pytest

from rl_stocks.data.validation.expanded_transfer import PROTOCOL, protocol
from rl_stocks.environment.execution.simulator import SimulationConfig
from rl_stocks.reporting.expanded_transfer import LABELS, load
from rl_stocks.runtime.colab.expanded_transfer import required_files, runtime, verify


def test_runtime_keeps_the_frozen_protocol_and_default_simulator():
    spec = runtime()
    study = protocol()
    assert spec["protocol"] == PROTOCOL
    assert spec["dataset"] == study["dataset"]
    assert spec["automatic_retry"] is False
    assert spec["timeout_seconds"] == 3600
    assert spec["claim"] == ".runtime/expanded-transfer-v2-claim.json"
    assert SimulationConfig().max_holding == 20
    with pytest.raises(ValueError, match="simulation limits"):
        SimulationConfig(max_holding=21)


def test_required_inputs_are_regular_files():
    files = required_files()
    assert files and all(path.is_file() and not path.is_symlink() for path in files)
    names = {str(path) for path in files}
    assert any(name.endswith("cdb93a33cbfd12c85a0d7ea50af8e0e8843356407b1fbcc8124efa0792d2223b/dataset.json")
               for name in names)
    assert any("policy_trees" in name for name in names)
    assert any(name.endswith("acquisition.json") for name in names)


def test_worker_rejects_a_dirty_or_promoted_replay(tmp_path):
    folder = Path(tmp_path)
    (folder / "replay.json").write_text("{}")
    (folder / "completion.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        verify(folder, {}, {"revision": "a" * 40, "dirty": " M file"}, "hash")


def test_report_labels_cover_every_frozen_arm():
    spec = protocol()
    assert set(LABELS) == set(spec["arms"])
    replay = Path("results/expanded-transfer-2026-12-30/replay.json")
    if replay.exists():
        result = load(replay)
        assert set(result["coverage"]) >= {"DOW", "FOX"}
