import pytest

from rl_stocks.evaluation.peer_inventory import inventory


def test_reentry_requires_observed_fill_after_full_exit_and_keeps_immediate_stop():
    rows = [dict(session=f"2018-01-0{i}", quantity=q, raw_action=[1])
            for i, q in enumerate([5, 0, 0, 0], 1)]
    events = [dict(time="2018-01-02T21:00", quantity=0, reason="holding_limit"),
              dict(time="2018-01-03T14:30", quantity=6, delta=6, fee=.4, impact=.6),
              dict(time="2018-01-03T21:00", quantity=0, reason="stop")]
    forecasts = [([-.002, -.0001], [-1, 0, 1])] * 4
    result = inventory(rows, events, forecasts)
    assert result["after_mandatory_exit"] == result["different_request_with_inventory"] == 2
    assert result["mismatch"] == 2 and result["same_side_reentry"] == 1
    assert result["cash_ranked_first"] == result["flat_prior_requests_cash"] == 1
    assert result["entry_fees_impact"] == 1
    assert result["after_holding_limit"] == 1 and result["after_stop"] == 0
    events[0]["reason"] = "close"
    assert inventory(rows, events, forecasts)["same_side_reentry"] == 0


def test_partial_exit_and_initial_position_are_excluded():
    rows = [dict(session="2018-01-02", quantity=2, raw_action=[1]),
            dict(session="2018-01-03", quantity=3, raw_action=[1])]
    events = [dict(time="2018-01-02", quantity=2, reason="target_near")]
    forecasts = [([-.1, .1], [-1, 1, 1])] * 2
    assert not inventory(rows, events, forecasts)
    with pytest.raises(ValueError):
        inventory(rows, events, [([0, 0], [0, 0, 0])]*2)
