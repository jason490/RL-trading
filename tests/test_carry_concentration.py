import numpy as np
import pytest

from rl_stocks.evaluation.carry_concentration import concentration, contributions, peak_session


def test_exclusions_use_observed_cash_flows_and_equal_symbol_weights():
    dates = ["2018-01-29", "2018-01-30", "2018-01-31", "2018-02-01", "2018-02-02", "2018-02-05"]
    daily = np.array([10., -12., 4., 1., 2., 3.])
    panel = np.outer([0., 1., 2.], daily)
    result = concentration(panel, ["A", "B", "C"], dates)
    assert result["total_pp"] == 8
    assert result["best_date"] == dates[0]
    assert result["worst_date"] == dates[1]
    assert result["positive_dates"] == 5 and result["positive_symbols"] == 2
    assert result["excluding_best_date_pp"] == -2
    assert result["excluding_best_five_dates_pp"] == -12
    assert result["excluding_largest_five_absolute_dates_pp"] == 1
    assert result["excluding_best_month_pp"] == 2
    assert result["excluding_best_symbol_pp"] == 4
    assert result["excluding_best_two_symbols_pp"] == 0
    assert result["months_pp"] == {"2018-01": 2, "2018-02": 6}
    for invalid in (dates[::-1], [dates[0]] * 6, dates[1:]):
        with pytest.raises(ValueError):
            concentration(panel, ["A", "B", "C"], invalid)
    with pytest.raises(ValueError):
        concentration(panel, ["A", "B", "A"], dates)
    panel[1, 1] = np.nan
    with pytest.raises(ValueError):
        concentration(panel, ["A", "B", "C"], dates)


def test_request_partition_includes_identical_requests_and_divides_by_accounts_and_seeds():
    daily = np.ones((3, 2, 4))
    separated = daily.copy()
    separated[:, 1, 0] = -1
    separated[:, 1, 1] = 0
    result = contributions(daily, separated, daily, 2 * daily)
    assert sum(r["count"] for r in result.values()) == 24
    assert result["1/-1"] == dict(count=3, intraday_pp=.5, net_pp=1)
    assert result["1/1"] == dict(count=18, intraday_pp=3, net_pp=6)
    assert sum(r["net_pp"] for r in result.values()) == 8
    with pytest.raises(ValueError):
        contributions(daily[1:], separated, daily, daily)
    with pytest.raises(ValueError):
        contributions(daily * 2, separated, daily, daily)


def test_peak_uses_mean_net_change_and_separates_requests_from_held_positions():
    daily = np.zeros((2, 6, 2, 3))
    separated = daily.copy()
    separated[:, 2, :, 2] = 3
    separated[0, 2, 0, 0] = 10
    separated[1, 2, 1, 1] = -50
    separated[:, 0, :, 2] = -1
    separated[0, 4, :, 2] = 1
    peak = peak_session(daily, separated, ["a", "b", "c"])
    assert peak["session"] == "c" and peak["better_accounts"] == 4
    assert peak["separated"]["requests"]["-1"] == 4
    assert peak["separated"]["inherited"]["1"] == 2
    assert peak["separated"]["closing"]["0"] == 4
    assert peak["separated"]["net_pp"] == 3
    with pytest.raises(ValueError):
        peak_session(daily, separated, ["a", "b"])
