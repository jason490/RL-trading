import numpy as np
import pytest

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.training.supervised.carry_runner import run
from rl_stocks.training.supervised.peer import groups, protocol, relative, validate


def test_peer_centering_is_simultaneous_and_separates_funds():
    funds = np.array([True, True, False, False])
    x = np.array([[1], [5], [100], [104], [7], [7], [1], [3]])
    centered = relative(x, funds)
    np.testing.assert_array_equal(centered[:, 0], [-2, 2, -2, 2, 0, 0, -1, 1])
    x[4:] = 0
    np.testing.assert_array_equal(relative(x, funds)[:4], centered[:4])
    with pytest.raises(ValueError):
        relative(x[:-1], funds)


def test_peer_rejects_incomplete_duplicate_and_delayed_panels():
    accounts = sorted([f"{s}-train-0" for s in UNIVERSE] + [f"other{i}" for i in range(22)])
    rows = [[k, str(day), str(day+1), str(day+2)] for day in (1, 2) for k in accounts]
    assert groups(rows).sum() == 4
    for invalid in [rows[1:], rows[::-1], rows[:26]*2, rows[:-1]+[rows[-2]]]:
        with pytest.raises(ValueError):
            groups(invalid)
    rows[1][1] = "0"
    with pytest.raises(ValueError):
        groups(rows)


def test_peer_source_and_execution_constraints(tmp_path):
    assert protocol()["seeds"] == [11, 23, 37]
    with pytest.raises(ValueError):
        validate({"rows": []})
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path, peer_study=True)


def test_owned_kernel_expiry_timer_uses_remaining_deadline():
    import runpy
    from unittest.mock import Mock

    arm = runpy.run_path("scripts/check_peer_kernel.py")["arm"]
    timer = Mock()
    release = Mock()
    arm(3600, release, clock=lambda: 90, timer=timer)
    timer.assert_called_once_with(3510, release)
    timer.return_value.start.assert_called_once_with()
    assert timer.return_value.daemon
    release.assert_not_called()
    for bad in (89, 3691, float("nan")):
        with pytest.raises(ValueError):
            arm(bad, release, clock=lambda: 90, timer=timer)


def test_peer_recovery_requires_exact_charged_interruption(tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from rl_stocks.runtime.colab.peer import reviewed_claim

    path = Path("results/peer-payoffs-2026-12-26/interruption.json")
    dest = tmp_path/path
    dest.parent.mkdir(parents=True)
    dest.write_bytes(path.read_bytes())
    receipt = json.loads(dest.read_bytes())
    claim = tmp_path / protocol()["claim"]
    claim.parent.mkdir()
    claim.write_text(json.dumps(receipt["binding"]))
    ledger = SimpleNamespace(active=dict(receipt, protocol=receipt["binding"], status="stopped"),
                             value=dict(consumed=receipt["project_units"], budget_stopped=False))
    reviewed = reviewed_claim(tmp_path, ledger)
    assert reviewed["claim"] != protocol()["claim"]
    assert dict(reviewed, claim=protocol()["claim"]) == protocol()
    for key, bad in (("status", "active"), ("cleanup_verified", False), ("charged", 0)):
        saved = ledger.active[key]
        ledger.active[key] = bad
        with pytest.raises(ValueError):
            reviewed_claim(tmp_path, ledger)
        ledger.active[key] = saved
