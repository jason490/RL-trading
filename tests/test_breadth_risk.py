from copy import deepcopy

import numpy as np
import pytest
from test_session_risk import INTERVALS

from rl_stocks.core.contracts import UNIVERSE
from rl_stocks.evaluation.breadth_risk import REFERENCES, paired
from rl_stocks.evaluation.session_risk import gate
from rl_stocks.features.market.breadth import breadth
from rl_stocks.training.supervised.breadth_data import transform
from rl_stocks.training.supervised.breadth_spec import protocol


def test_same_time_stock_inputs_ignore_funds_labels_and_future():
    keys = sorted([f"stock{i}" for i in range(22)]+[f"{s}-train-0" for s in UNIVERSE])
    times = [f"2018-01-0{i}T21:15:00+00:00" for i in range(1, 5)]
    rows = [[k, *times[i:i+3], [-.1 if j % 2 else .1, .03], [1, 0]]
            for i in (0, 1) for j, k in enumerate(keys)]
    original = transform(rows[:26])
    changed = deepcopy(rows)
    for j, r in enumerate(changed):
        if j >= 26 or "-train-" in r[0]:
            r[4][0] = 1000.
        r[5] = [0, 1]
    assert [r[4] for r in original] == [r[4] for r in transform(changed)[:26]]
    assert len(original[0][4]) == len(protocol()["features"]) == 5
    changed[1][1] = times[1]
    with pytest.raises(ValueError):
        transform(changed)
    with pytest.raises(ValueError):
        breadth([(times[1], .1, .03)]*22, times[0])
    assert breadth([(times[0], .1, .03), (times[0], -.1, .03)]*11, times[0]) == [0., .1, .5, .03]


def test_reference_alignment_and_published_score_required():
    meta = dict(year=2018, seed=11, training_rows=100, probe_rows=1, prior=[.1, .1],
                keys_sha256="keys", samples_sha256="sample")
    row = dict(metadata=dict(meta, arm="volatility"), predictions=[[.5, .5]])
    y = np.array([[0, 1]])
    np.testing.assert_array_equal(paired(row, "volatility", meta, y, .25), [[.25, .25]])
    with pytest.raises(ValueError):
        paired(row, "volatility", dict(meta, samples_sha256="drift"), y, .25)
    with pytest.raises(AssertionError):
        paired(row, "volatility", meta, y, .5)


def test_breadth_gate_requires_both_frozen_references():
    errors = np.full((5, 2), .2)
    row = dict(prior=errors, volatility=errors, separated=errors*.9, breadth=errors*.9)
    results = dict.fromkeys((11, 23, 37), row)
    assert not gate(results, INTERVALS, references=REFERENCES, candidate="breadth")["passed"]
    row["breadth"] = errors*.8
    assert gate(results, INTERVALS, references=REFERENCES, candidate="breadth")["passed"]
