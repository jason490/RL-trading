from dataclasses import replace
from datetime import date, timedelta
import math

import pytest
from test_core import bar

from rl_stocks.features.market_structure.swing import NAMES, measurements

pytest.importorskip("swingtrend")


def series():
    closes = [100 + 14 * math.sin(i*.21) + 8 * math.sin(i*.067) for i in range(200)]
    return [bar(str(date(2019, 1, 1)+timedelta(days=i)), x, x+1, x-1, x)
            for i, x in enumerate(closes)]


def test_prefix_parity_includes_breakouts_and_reversals():
    bars = series()
    full = measurements(bars)
    assert all(len(r) == len(NAMES) for r in full)
    assert any(r[5] for r in full) and any(r[6] for r in full)
    for i in range(1, len(bars)+1):
        assert measurements(bars[:i]) == full[:i]
    for row in full:
        for j in (7, 9, 11):
            assert row[j+1] or row[j] == 0.


def test_forward_only_splits_and_late_bars():
    bars = series()
    adjusted = [replace(b, open=b.open/2, high=b.high/2, low=b.low/2,
                        close=b.close/2, split=2 if i == 60 else 1)
                for i, b in enumerate(bars[60:], 60)]
    assert measurements(bars[:60]+adjusted) == measurements(bars)
    with pytest.raises(ValueError, match="availability"):
        measurements([replace(bars[0], available_time=bars[1].available_time), *bars[1:]])
    with pytest.raises(ValueError, match="instrument"):
        measurements([*bars[:-1], replace(bars[-1], symbol="X")])


def test_swing_study_uses_isolated_inputs_and_colab(tmp_path):
    import numpy as np

    from rl_stocks.models.carry import predict
    from rl_stocks.training.supervised import swing_data, swing_spec
    from rl_stocks.training.supervised.carry_runner import run

    assert swing_spec.protocol()["arms"] == ["ridge", "swing"]
    with pytest.raises(ValueError):
        swing_data.validate({})
    with pytest.raises(RuntimeError):
        run(tmp_path, swing_study=True)
    assert predict(np.zeros((16, 4, 21)), np.zeros((2, 20))).shape == (16, 2, 4)
    with pytest.raises(ValueError):
        predict(np.zeros((16, 4, 21)), np.zeros((2, 13)))
