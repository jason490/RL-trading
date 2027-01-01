import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from rl_stocks.evaluation.leave_long_interaction import run, screen
from rl_stocks.evaluation.leave_long_interaction_spec import (
    PARENT_EVALUATION,
    PARENT_PROTOCOL,
    PROTOCOL,
    ROOT,
    parent_evaluation,
    protocol,
    raw_protocol,
)
from rl_stocks.runtime.colab.leave_long_interaction import (
    LeaveLongInteractionJob,
    prepare_input,
    required_files,
    runtime,
)
from rl_stocks.training.supervised.leave_long_interaction import (
    FEATURES,
    INTERACTION_PAIR,
    TREND_INDEX,
    VOL_INDEX,
    action,
    fit,
    fit_from_arrays,
    predict,
)


def test_registered_protocol_and_parent_bindings():
    raw = raw_protocol()
    spec = protocol()
    parent_eval = parent_evaluation()
    assert raw["schema"] == "leave-long-interaction-v1"
    assert raw["parent_protocol"] == PARENT_PROTOCOL
    assert raw["parent_evaluation"] == PARENT_EVALUATION
    assert spec["dataset"] == spec["parent"]["dataset"]
    assert parent_eval["protocol"] == PARENT_PROTOCOL
    assert parent_eval["seed"] == 11


def test_interaction_standardization_penalty_and_prediction():
    rng = np.random.default_rng(7)
    x = rng.normal(loc=2.0, scale=3.0, size=(64, len(FEATURES)))
    z = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    raw_prod = z[:, VOL_INDEX] * z[:, TREND_INDEX]
    z_prod = (raw_prod - raw_prod.mean()) / max(raw_prod.std(), 1e-8)
    true_cash = 0.002 - 0.001 * z[:, VOL_INDEX] + 0.003 * z[:, TREND_INDEX] - 0.005 * z_prod
    true_short = 2.0 * true_cash - 0.0006
    targets = np.column_stack([true_cash, true_short])

    model = fit_from_arrays(x, targets, before="2019-01-01", last_label="2018-12-31")
    assert model["interaction_pair"] == list(INTERACTION_PAIR)
    assert model["interaction_mean"] == pytest.approx(float(raw_prod.mean()))
    assert model["interaction_scale"] == pytest.approx(float(max(raw_prod.std(), 1e-8)))
    assert np.asarray(model["weights"]).shape == (len(FEATURES) + 2, 2)

    design = np.column_stack([np.ones(len(x)), z, z_prod])
    expected_w = np.linalg.solve(design.T @ design + np.diag([0.0] + [1.0] * 8), design.T @ targets)
    assert np.allclose(model["weights"], expected_w)

    for row_idx in (0, 17, 63):
        pred = predict(model, x[row_idx])
        assert pred == pytest.approx(design[row_idx] @ expected_w)
        assert action(*pred)[0] in (-1.0, 0.0, 1.0)


def test_constant_feature_uses_scale_floor():
    x = np.ones((16, len(FEATURES)))
    targets = np.zeros((16, 2))
    model = fit_from_arrays(x, targets)
    assert model["interaction_scale"] == 1e-8
    assert predict(model, x[0]) == pytest.approx((0.0, 0.0))


def test_remote_study_dispatch_allowlist():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import remote_short_permission as remote

        assert remote.resolve_study({})[0] == "short-permission"
        assert remote.resolve_study({"RL_OPEN_HOLD_STUDY": "leave-long"}) == (
            "leave-long",
            "rl_stocks.evaluation.leave_long",
            "rl_stocks.evaluation.leave_long_spec",
            "leave-long-completion-v1",
        )
        assert remote.resolve_study({"RL_OPEN_HOLD_STUDY": "leave-long-interaction"}) == (
            "leave-long-interaction",
            "rl_stocks.evaluation.leave_long_interaction",
            "rl_stocks.evaluation.leave_long_interaction_spec",
            "leave-long-interaction-completion-v1",
        )
        with pytest.raises(ValueError, match="unsupported open-hold study"):
            remote.resolve_study({"RL_OPEN_HOLD_STUDY": "unknown"})
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def test_owned_cpu_guard_and_upload_packaging(tmp_path):
    assert LeaveLongInteractionJob.worker_options == (
        "--env",
        "RL_OPEN_HOLD_STUDY=leave-long-interaction",
    )
    assert runtime()["protocol"] == PROTOCOL
    files = required_files(ROOT)
    assert len(files) == 2
    assert files[1].name == "evaluation.json"
    with pytest.raises(RuntimeError, match="Colab"):
        run(tmp_path)
    with pytest.raises(RuntimeError, match="Colab"):
        fit({})


def test_screen_requires_parent_reproduction_and_gates_repeats(monkeypatch, tmp_path):
    from rl_stocks.evaluation import leave_long_interaction as study

    parent_spec = protocol()["parent"]
    parent_eval = parent_evaluation()
    parent_cand = parent_eval["results"]["training"]["candidate"]
    passing_groups = {
        g: dict(excess=1.0, drawdown=-12.0, holding_drawdown=-10.0, median_stock_excess=1.0)
        for g in ("stocks", "etfs")
    }
    training = dict(
        control=dict(groups=dict(all=dict(net=66.39))),
        parent_candidate=parent_cand,
        candidate=dict(groups=passing_groups, years={"2019": dict(rising=True, excess=-1.5)}),
    )
    assert screen(training, parent_spec, parent_eval)["passed"] is True
    tampered = dict(training, parent_candidate=dict(parent_cand, requests=dict(long=0, cash=0, short=0)))
    assert screen(tampered, parent_spec, parent_eval)["parent_reproduced"] is False
    assert screen(tampered, parent_spec, parent_eval)["passed"] is False

    for passed in (False, True):
        seeds, fees = [], []

        def fake_trial(seed, train, windows, pspec, peval):
            seeds.append(seed)
            return dict(
                seed=seed,
                screen=dict(
                    control_reproduced=True,
                    parent_reproduced=True,
                    window=passed,
                    rising_years=True,
                    passed=passed,
                ),
                models={p: {"candidate": {}} for p in windows},
                results={p: {} for p in windows},
            )

        def fake_replay(episode, models, arm, config):
            fees.append((config.fee_bps, config.impact_bps))
            return {}

        out = tmp_path / str(passed)
        out.mkdir()
        monkeypatch.setattr(study, "require_colab_cpu", lambda: None)
        monkeypatch.setattr(study, "read_dataset", lambda path: {})
        monkeypatch.setattr(study, "original_episodes", lambda data, split: {})
        monkeypatch.setattr(study, "panels", lambda data, spec: {"training": {"a": {}}, "development": {"a": {}}})
        monkeypatch.setattr(study, "trial", fake_trial)
        monkeypatch.setattr(study, "replay", fake_replay)
        monkeypatch.setattr(study, "summarize_arm", lambda runs, years: {})
        assert study.run(out)["passed"] is passed
        assert seeds == ([11, 23, 37] if passed else [11])
        assert fees == ([(0.0, 2.0)] * 2 if passed else [])


def test_published_interaction_artifacts_and_cleanup_receipt():
    import json
    from rl_stocks.evaluation.leave_long_interaction_spec import OUTPUT
    from rl_stocks.inference.bundle import checksum

    cleanup = json.loads((OUTPUT / "cleanup.json").read_bytes())
    completion = json.loads((OUTPUT / "completion.json").read_bytes())
    evaluation = json.loads((OUTPUT / "evaluation.json").read_bytes())

    assert cleanup["verified_shutdown"] is True
    for rel, expected_sha in cleanup["published_sha256"].items():
        assert checksum(ROOT / rel) == expected_sha
    assert completion["files"]["evaluation.json"] == checksum(OUTPUT / "evaluation.json")
    assert evaluation["protocol"] == PROTOCOL
    assert evaluation["parent_evaluation"] == PARENT_EVALUATION
    assert evaluation["passed"] is True
    assert evaluation["screen"] == {
        "control_reproduced": True,
        "parent_reproduced": True,
        "window": True,
        "rising_years": True,
        "passed": True,
    }
    assert [c["seed"] for c in evaluation["confirmations"]] == [23, 37]
    assert set(evaluation["zero_fee"]) == {"training", "development"}
    assert evaluation["development_used_for_selection"] is False
    assert evaluation["retired_test_access"] is False
    assert evaluation["performance_promotion"] is False

