from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta

import pytest

from rl_stocks.core.contracts import Bar
from rl_stocks.data.validation.expanded_transfer import protocol, qualify
from rl_stocks.evaluation.expanded_transfer import check_controls, leaders
from rl_stocks.evaluation.sector_breadth import SCALARS, average


def histories(n=74):
    series, raw, reference = [], [], {}
    for i in range(n):
        d = str(date(2018, 1, 1)+timedelta(days=i))
        open_time, close, available = d+"T14:00:00+00:00", d+"T21:00:00+00:00", d+"T21:15:00+00:00"
        reference[d] = (open_time, close, available)
        series.append(Bar("ABC", d, open_time, close, available, available, "yahoo", "yahoo", "mock",
                          10., 11., 9., 10., 200., dividend=.2 if i == 55 else 0.,
                          adjustments="split_adjusted_with_dividends"))
        raw.append({"date": d, "Open": 10., "High": 11., "Low": 9., "Close": 10., "Volume": 200.,
                    "Stock Splits": 2. if i == 34 else 0., "Dividends": series[-1].dividend})
    return series, [{"symbol": "ABC", "rows": raw}], reference


def test_original_bar_fields_and_daily_warmup():
    bars, raw, ref = histories()
    ep, receipt = qualify(bars, raw, "ABC", ref, list(ref))
    assert ep["bars"][0]["session"] == bars[49].session
    assert receipt["raw_rows"] == 74 and receipt["indicator_rows"] == 25
    assert receipt["source_splits"] == receipt["dividends"] == receipt["normalized_split_factor"] == 1
    raw[0]["rows"][55]["Dividends"] = 0.
    with pytest.raises(ValueError, match="source field"):
        qualify(bars, raw, "ABC", ref, list(ref))


def test_short_history_cannot_introduce_gap_late_bar_or_extra_split():
    bars, raw, ref = histories()
    with pytest.raises(ValueError, match="gap"):
        qualify(bars[:51]+bars[52:], raw, "ABC", ref, list(ref))
    later = [*bars[:-1], replace(bars[-1], available_time=bars[-1].session+"T22:00:00+00:00")]
    with pytest.raises(ValueError, match="timestamp"):
        qualify(later, raw, "ABC", ref, list(ref))
    bars[-1] = replace(bars[-1], split=2.)
    with pytest.raises(ValueError, match="split"):
        qualify(bars, raw, "ABC", ref, list(ref))


def test_invalid_baselines_or_missing_arms_are_rejected():
    spec = protocol()
    cells = {arm: {"paired": {str(s): dict(holding_sha256="same") for s in spec["seeds"]},
                   "symbols": {"X": dict(net=.5, holding=.7)}} for arm in spec["arms"]}
    assert check_controls(cells, spec) == {"X": ["holding"]}
    assert leaders(dict(a=dict(net=2., holding=1.), b=dict(net=2., holding=1.))) == ["a", "b"]
    wrong = deepcopy(cells)
    wrong["policy"]["paired"]["23"]["holding_sha256"] = "different"
    with pytest.raises(ValueError, match="holding"):
        check_controls(wrong, spec)
    del cells["policy"]
    with pytest.raises(ValueError, match="roster"):
        check_controls(cells, spec)


def test_shorter_years_are_never_averaged_together_with_full_period():
    entry = {k: 1. for k in SCALARS}
    short = dict(entry, annual={"2019": [0., 0.], "2020": [2., 1.]}, execution={})
    assert average([short]*3)["annual"] == short["annual"]
    full = dict(short, annual={**short["annual"], "2018": [3., 4.]})
    with pytest.raises(ValueError, match="execution years"):
        average([short, full])
