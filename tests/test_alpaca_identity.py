import runpy
from pathlib import Path

import pytest

inventory = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/audit_alpaca_identity.py"))["inventory"]


def test_source_field_inventory_checks_entire_window_and_no_later_fields():
    dates = ["2018-01-02", "2018-01-03", "2021-01-04"]
    raw = [dict(symbol="X", timestamp=day+"T00:00:00Z") for day in dates]
    raw[1]["second_day"] = True
    raw[-1]["outside"] = True
    bars = [dict(symbol="X", session=day) for day in dates]
    part = dict(provenance=dict(request=dict(symbol="X"), capabilities=dict(provider="alpaca")),
                raw_source=dict(data={"X": raw}), bars=bars)
    sessions, names = inventory(part, "X", dates[:2])
    assert sessions == dates[:2]
    assert names["daily"] == {"symbol", "timestamp", "second_day"}
    with pytest.raises(ValueError, match="unmatched"):
        inventory(part, "Y", dates[:2])
    raw[1]["timestamp"] = raw[0]["timestamp"]
    with pytest.raises(ValueError, match="unaligned"):
        inventory(part, "X", dates[:2])
