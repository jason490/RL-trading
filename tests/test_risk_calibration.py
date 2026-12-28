import numpy as np
import pytest

from rl_stocks.evaluation.risk_calibration import calibration, periods


def test_inclusive_lower_edges_and_exact_pooled_loss():
    p = np.array([0, .05, .1, .25, .5, .75, 1])
    y = np.array([0, 0, 0, 1, 1, 1, 0])
    result = calibration(p, y, np.full(7, .5))
    assert [v["count"] for v in result["bins"].values()] == [1, 1, 1, 1, 1, 2]
    assert result["bins"]["0.75"]["observed"] == .5
    assert result["total"]["excess_sse"] == pytest.approx(sum((p-y)**2)-7*.25)
    for invalid in (p+1, p[:5], np.full(7, np.nan)):
        with pytest.raises(ValueError):
            calibration(invalid, y, p)


def test_march_union_includes_both_edges_once():
    masks = periods([("2020-02-28", "2020-03-02"), ("2020-03-02", "2020-03-03"),
                     ("2020-03-31", "2020-04-01"), ("2020-04-01", "2020-04-02")])
    assert masks["march"].tolist() == [True, True, True, False]
    np.testing.assert_array_equal(masks["march"].astype(int)+masks["other"], masks["full"])


def test_both_studies_require_exact_report_identity(tmp_path):
    from rl_stocks.evaluation.risk_calibration import audit

    (tmp_path / "evaluation.json").write_text("{}")
    for folder in ("session_trees", "session_risk"):
        with pytest.raises(ValueError, match="registered evaluation"):
            audit(tmp_path, "invalid", folder)
