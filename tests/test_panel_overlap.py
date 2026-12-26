import numpy as np
import pytest

from rl_stocks.evaluation.panel_overlap import sensitivity


def test_event_exclusion_covers_the_exit_open_and_offsets_partition_rows():
    dates = [str(i) for i in range(8)]
    prior = np.ones(6)
    model = np.array([1., 0., 0., 0., 1., 1.])
    result = sensitivity(model, prior, dates, "3", 2)
    assert result["strongest_date"] == "3"
    assert result["excluding_event"] == result["excluding_strongest"] == dict(rows=3, reduction=0.)
    assert result["full"] == dict(rows=6, reduction=.5)
    assert result["positive_offsets"] == 2 and sum(x["rows"] for x in result["offsets"]) == 6
    assert sensitivity(model, prior, dates, "7", 2)["excluding_event"]["rows"] == 5
    assert sensitivity(model, prior, dates, "0", 2)["excluding_event"]["rows"] == 5


def test_reject_invalid_timing_and_handle_zero_loss():
    dates = list("abcdef")
    x = np.zeros(4)
    assert sensitivity(x, x, dates, "b", 2)["full"]["reduction"] is None
    for bad in (dates[:-1], dates[::-1], list("abbdef")):
        with pytest.raises(ValueError):
            sensitivity(x, x, bad, "b", 2)
