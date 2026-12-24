"""Identities for paired multinomial payoff forecasts."""

import json
from pathlib import Path

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import downside_spec

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = "c714cf2faffa2018d25e0bd1f91cb8b8e5eabd72c5ea35470ae0acd481d3c9cd"
PAYLOAD = "5c606032351f78df38fba22e64bd2197c9c569e8a7c51ebc2c57800f4f282368"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/payoff_distribution.json").read_bytes())
    ref = downside_spec.protocol()
    paired = ("dataset", "parent", "years", "seeds", "arms", "replicates", "params",
              "minimum_skill", "minimum_years", "minimum_seeds", "tolerance")
    if (digest(spec) != PROTOCOL or spec["reference"] != downside_spec.PROTOCOL
            or any(spec[k] != ref[k] for k in paired) or spec["tail"] != ref["loss"]):
        raise ValueError("fixed distribution and paired downside protocols required")
    return spec
