from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from test_core import bar

from rl_stocks.features.momentum.ema_smi import NAMES, augmented_daily, measurements
from rl_stocks.features.registry.assemble import assemble


def series():
    return [bar((date(2020, 1, 1) + timedelta(days=i)).isoformat(), 100+i, 101+i, 99+i, 100+i)
            for i in range(100)]


def test_smi_scaling_and_unchanged_daily_inputs():
    bars = series()
    values = measurements(bars)
    assert values[33][-3:] == [0., 0., 0.]
    # The first window spans 99 to 135 with close 134.
    assert values[34][-3:] == pytest.approx([17/18, 17/18, 1.])
    assert values[1][:3] == pytest.approx([101/100.25-1, 101/(100+1/7)-1, 1])
    base, schema = assemble(bars)
    rows, names = augmented_daily(bars)
    assert names == schema + list(NAMES)
    assert rows and len(rows) == len(base)
    for row, ref in zip(rows, base, strict=True):
        assert row == dict(ref, values=ref["values"] + values[ref["bar"]])


def test_split_continuity_prefix_and_flat_range():
    bars = series()
    after = [replace(b, split=2 if i == 45 else 1, open=b.open/2, high=b.high/2,
                     low=b.low/2, close=b.close/2) for i, b in enumerate(bars[45:], 45)]
    values = measurements(bars)
    np.testing.assert_allclose(measurements(bars[:45] + after), values)
    assert measurements(bars[:60]) == values[:60]
    flat = [replace(b, open=1, high=1, low=1, close=1) for b in bars]
    assert measurements(flat)[-1] == [0.]*6


def test_delayed_and_mixed_series_rejected():
    bars = series()
    with pytest.raises(ValueError, match="availability"):
        measurements([replace(bars[0], available_time=bars[-1].available_time), *bars[1:]])
    with pytest.raises(ValueError, match="symbol"):
        augmented_daily([*bars[:-1], replace(bars[-1], symbol="QQQ")])
