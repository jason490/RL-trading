from copy import deepcopy

import pytest

from rl_stocks.runtime.colab.budget import BudgetStop, Ledger, Usage


def test_provider_admission_preserves_old_history_and_tracks_new_usage(tmp_path):
    now = [0.]
    ledger = Ledger(tmp_path / "ledger.json", lambda: now[0])
    ledger.value["minimum_account_balance"] = 150
    ledger.begin("old", Usage(200., 0., 0))
    ledger.finish(True)
    ledger.value["consumed"] = 149.9
    history = deepcopy(ledger.value["attempts"])
    ledger.use_colab_limits(Usage(2., 0., 0), "standing authorization")
    ledger = Ledger(ledger.path, lambda: now[0])
    assert ledger.provider_limits and ledger.value["attempts"] == history
    assert ledger.remaining_project_units is None
    ledger.begin("new", Usage(2., 0., 0), timeout_seconds=14400)
    now[0] = 8000
    ledger.observe(Usage(1.8, .08, 1))
    ledger.guard()
    ledger.finish(True)
    assert ledger.value["consumed"] == pytest.approx(150.1)
    ledger.settle_stopped("new", Usage(1.75, 0., 0))
    assert not ledger.value["budget_stopped"]
    assert ledger.value["consumed"] == pytest.approx(150.15)


@pytest.mark.parametrize("reason", ["active", "unresolved", "meter", "stopped", "children"])
def test_migration_cannot_override_safety_stop_or_active_sessions(tmp_path, reason):
    ledger = Ledger(tmp_path / "ledger.json")
    ledger.begin("old", Usage(200., 0., 0))
    ledger.finish(reason != "unresolved")
    if reason == "children":
        ledger.active["children"] = {"owned": {"status": "cleanup_failed"}}
    ledger.value["budget_stopped"] = reason == "stopped"
    usage = Usage(200, int(reason == "meter"), int(reason == "active"))
    before = deepcopy(ledger.value)
    with pytest.raises(BudgetStop):
        ledger.use_colab_limits(usage, "standing authorization")
    assert ledger.value == before


def test_provider_timeout_stops_without_restarting(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json", lambda: 0.)
    idle = Usage(0., 0., 0)
    ledger.use_colab_limits(idle, "standing authorization")
    ledger.begin("owned", idle, timeout_seconds=100)
    with pytest.raises(BudgetStop):
        ledger.guard(100)
    ledger.finish(True)
    with pytest.raises(BudgetStop):
        ledger.begin("new", idle)
