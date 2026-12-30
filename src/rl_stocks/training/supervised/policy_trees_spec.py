"""Identity and action vocabulary shared by the 20-session policy learner."""

import json
from itertools import product

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import carry_spec as parent

ROOT = parent.ROOT
PROTOCOL = "5ae02036c497dc8afa50decc41e1840a18b15ddb58966875dfd7da584a72b34a"
PAYLOAD = "9a5f997da49b9a0c71151812baee175a9e2f35394141b9bdf07275c2557b5e50"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/policy_trees.json").read_bytes())
    if (digest(spec) != PROTOCOL or spec["parent_protocol"] != parent.PROTOCOL
            or spec["input_features"] != parent.PAYLOAD
            or any(spec[k] != parent.protocol()[k] for k in ("dataset", "seeds", "years", "start"))):
        raise ValueError("registered policy trees and original feature panel required")
    return spec


def menu(spec):
    levels = spec["distances"]
    return [(0., 0., 0., 0.), *product(spec["exposure"], levels, levels, levels)]
