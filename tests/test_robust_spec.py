import pytest

from rl_stocks.training.supervised import panel_spec, robust_spec


def test_robust_panel_rejects_changed_parent():
    spec = robust_spec.protocol()
    assert spec["input"] == panel_spec.PAYLOAD
    assert spec["seeds"] == [11, 23, 37]
    with pytest.raises(ValueError, match="unchanged panel"):
        robust_spec.matched_payload({"protocol": panel_spec.PROTOCOL, "rows": []})


def test_fixed_evidence_and_payload_identity(monkeypatch):
    spec = robust_spec.protocol()
    parent = {"protocol": panel_spec.PROTOCOL, "rows": [[1]]}
    monkeypatch.setattr(robust_spec, "protocol", lambda: dict(spec, input=robust_spec.digest(parent)))
    with pytest.raises(ValueError, match="payload"):
        robust_spec.matched_payload(parent)
    wanted = dict(parent, protocol=robust_spec.PROTOCOL)
    monkeypatch.setattr(robust_spec, "PAYLOAD", robust_spec.digest(wanted))
    assert robust_spec.matched_payload(parent) == wanted
    assert parent["protocol"] == panel_spec.PROTOCOL
