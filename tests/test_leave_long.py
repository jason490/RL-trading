import pytest

from rl_stocks.evaluation.leave_long import profit_goal, robustness, screen, run
from rl_stocks.evaluation.leave_long_spec import protocol, PROTOCOL
from rl_stocks.runtime.colab.leave_long import LeaveLongJob, runtime
from rl_stocks.training.supervised.leave_long import action, advantages, samples, fit, predict


def bars():
    return [dict(session=f"2020-12-{i:02}", open=100., close=100., split=1., dividend=0.)
            for i in range(1, 7)]


def test_costs_and_corporate_action_timing():
    window = bars()
    window[0].update(dividend=77., split=2.)
    window[-1].pop("close")
    assert advantages(window) == pytest.approx((-.0006, -.0012 - .03 * 5 / 252))
    window[2]["split"] = 2.
    for bar in window[2:-1]:
        bar["close"] = 50.
    window[-1].update(open=45., dividend=1.)
    assert advantages(window) == pytest.approx((.08 - .0006, .16 - .0012 - .03 * 5 / 252))


def test_strict_purge_and_inclusive_last_label():
    rows = [dict(session="2020-11-20")] + bars()
    episode = dict(split="train", features=[[7] * 7] * 7, bars=rows)
    assert not list(samples({"a": episode}))
    for i, bar in enumerate(rows[1:-1]):
        bar["session"] = f"2020-11-{21+i}"
    rows[-1]["session"] = "2020-12-02"
    assert not list(samples({"a": episode}, before="2020-12-02"))
    assert list(samples({"a": episode}))[0][2] == "2020-12-02"
    episode["split"] = "validation"
    with pytest.raises(ValueError):
        list(samples({"a": episode}))


def test_decision_and_frozen_scaling():
    assert action(0, 0) == action(-1, -1) == (1., 1., 1., 1.)
    assert action(.001, .001)[0] == 0
    assert action(-1, 1)[0] == -1
    with pytest.raises(ValueError):
        action(float("nan"), 0)
    model = dict(means=[1.]*7, scales=[2.]*7, weights=[[1., 0.]] + [[0., 1.]]*7)
    assert predict(model, [3.]*7) == pytest.approx((1., 7.))


def test_concentration_and_rolling_windows():
    dates = [f"{year}-{month:02}-01" for year in (2018, 2019) for month in range(1, 13)]
    held = [dict(session=d, equity=100000) for d in dates]
    path = [dict(session=d, equity=99000 if i < 12 else 110000) for i, d in enumerate(dates)]
    runs = [dict(rows=path, baselines={"buy_hold": dict(rows=held)})]
    result = robustness(runs, protocol()["profit_goal"])
    assert len(result["rolling_12_months"]) == 13
    assert result["rolling_12_months"][-1]["net"] == pytest.approx(100*(110/99-1))
    assert result["annual_net"] == pytest.approx(100*(1.1**(252/24)-1))
    for c in result["concentration"].values():
        assert c["residual"] == pytest.approx(-1.)
    held.pop()
    with pytest.raises(ValueError):
        robustness(runs, protocol()["profit_goal"])


def test_screen_independent_from_higher_target():
    spec = protocol()
    groups = {g: dict(excess=1., drawdown=-12., holding_drawdown=-10., median_stock_excess=1.)
              for g in ("stocks", "etfs")}
    training = dict(control=dict(groups=dict(all=dict(net=66.39))),
                    candidate=dict(groups=groups, years={"2019": dict(rising=True, excess=-2.)}))
    assert screen(training, spec)["passed"]
    stats = {g: dict(annual_net=8., annual_excess=5., concentration={"year": dict(residual=1.)})
             for g in groups}
    assert profit_goal(groups, stats, spec)
    stats["stocks"]["annual_excess"] = 4.99
    assert not profit_goal(groups, stats, spec)
    training["control"]["groups"]["all"]["net"] = 65.
    assert not screen(training, spec)["passed"]


def test_owned_cpu_only():
    assert LeaveLongJob.worker_options == ("--env", "RL_OPEN_HOLD_STUDY=leave-long")
    assert runtime()["protocol"] == PROTOCOL
    with pytest.raises(RuntimeError, match="Colab"):
        run()
    with pytest.raises(RuntimeError, match="Colab"):
        fit({})


@pytest.mark.parametrize("passed", [False, True])
def test_gate_controls_repeats_and_fee_replay(monkeypatch, tmp_path, passed):
    from rl_stocks.evaluation import leave_long as study

    seeds, fees = [], []

    def trial(seed, train, windows, spec):
        seeds.append(seed)
        return dict(seed=seed, screen=dict(passed=passed), models={p: {"candidate": {}} for p in windows})

    def replay(episode, models, arm, config):
        fees.append((config.fee_bps, config.impact_bps))
        return {}

    # Exercise orchestration with no training or dataset access.
    monkeypatch.setattr(study, "require_colab_cpu", lambda: None)
    monkeypatch.setattr(study, "read_dataset", lambda path: {})
    monkeypatch.setattr(study, "original_episodes", lambda data, split: {})
    monkeypatch.setattr(study, "panels", lambda data, spec: {"training": {"a": {}}, "development": {"a": {}}})
    monkeypatch.setattr(study, "trial", trial)
    monkeypatch.setattr(study, "replay", replay)
    monkeypatch.setattr(study, "summarize_arm", lambda runs, years: {})
    assert study.run(tmp_path)["passed"] is passed
    assert seeds == ([11, 23, 37] if passed else [11])
    assert fees == ([(0., 2.)] * 2 if passed else [])
