from dataclasses import asdict

import numpy as np
import pytest
from test_core import bar

from rl_stocks.evaluation.forecast_reliability import classify, describe, labels


def test_hurdle_depends_on_paired_difference_and_strict_margin():
    payoffs = np.zeros((16, 5, 2))
    payoffs[:, :, 1] = [.001, -.001, .0006, 0, .001]
    payoffs[:8, 4, 1] -= .002
    payoffs[8:, 4, 1] += .002
    payoffs[:8, :2, :] += .01
    assert classify(payoffs).tolist() == [[1, 1], [-1, 1], [1, 0], [0, 0], [1, 0]]
    payoffs[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        classify(payoffs)


def test_ties_and_date_exclusion_and_matched_long_benchmark():
    r = describe([(1, 1, 1, 0, 2019), (-1, 1, -1, 1, 2020), (0, 0, 0, 0, 2020)])
    assert r["all"]["decisive"]["accuracy"] == 1
    assert r["all"]["decisive"]["long_accuracy"] == .5
    assert r["outside_june"]["decisive"]["short"]["accuracy"] is None
    assert r["2020"]["uncertain"]["outcome_ties"] == 1
    assert r["2020"]["uncertain"]["correct"] == 0


def test_exit_in_june_is_excluded_and_terminal_entry_is_unscored():
    bars = [asdict(bar(day)) for day in ("2020-05-28", "2020-05-29", "2020-06-01")]
    ep = dict(bars=bars, split="train", atr=[2.]*3)
    values = labels({"x": ep})
    assert len(values) == 1 and next(iter(values.values()))[1]
    with pytest.raises(ValueError):
        labels({"x": dict(ep, split="validation")})
