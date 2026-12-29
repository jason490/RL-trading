from copy import deepcopy

import numpy as np
import pytest
from test_volatility_context import sample

from rl_stocks.evaluation.breadth_risk import evaluate_features
from rl_stocks.runtime.colab.vix_risk import VixRiskJob
from rl_stocks.training.supervised import vix_risk_spec as study
from rl_stocks.training.supervised.session_trees_runner import check_record
from rl_stocks.training.supervised.vix_risk_data import FIELDS, transform, validate


def test_vix_asof_and_future_label_independence():
    prices = sample()
    times = [x["session"]+"T21:15:00+00:00" for x in prices[30:33]]
    row = ["A", *times, [.05, .02, .03], [0, 1]]
    rows = [row, ["B", *times, [.04, .03, .02], [1, 0]]]
    actual = transform(rows, prices)
    assert actual[0][4] == pytest.approx([.02, np.log(49), np.log(49/29)])
    assert actual[1][4][0] == .03 and actual[1][4][1:] == actual[0][4][1:]
    changed = deepcopy(rows)
    changed[0][5] = [1, 0]
    prices[30]["close"] = 999.
    assert transform(changed, prices)[0][4] == actual[0][4]
    with pytest.raises(ValueError, match="lagged"):
        transform(rows, prices[:29]+prices[30:])
    with pytest.raises(ValueError, match="calendar"):
        transform([row, ["B", times[0].replace("21:15", "21:17"), *row[2:]]], prices)
    with pytest.raises(ValueError, match="lagged"):
        transform([["A", times[0].replace("21:15", "21:14"), *row[2:]]], prices)


def test_known_vix_feature_order_and_matching_study():
    spec = VixRiskJob.configuration()
    assert spec["features"] == list(FIELDS) and len(FIELDS) == 3
    assert spec["arms"] == ["vix"] and spec["seeds"] == [11, 23, 37]
    assert study.PROTOCOL == VixRiskJob.runtime_sha256 and study.PAYLOAD != spec["risk_payload"]
    with pytest.raises(ValueError):
        validate({"fields": list(FIELDS), "rows": []})
    with pytest.raises(ValueError, match="registered"):
        evaluate_features(None, None, None, spec, None, "breadth")


def test_volatility_only_forests_cannot_masquerade_as_vix():
    meta = dict(arm="vix")
    tree = dict(children_left=[-1], children_right=[-1], feature=[-2], threshold=[-2.], value=[.25])
    record = dict(metadata=meta, trees=[[tree]*16, [tree]*16], predictions=[[.25, .25]])
    check_record(record, meta, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        check_record(record, meta, np.zeros((1, 1)))
