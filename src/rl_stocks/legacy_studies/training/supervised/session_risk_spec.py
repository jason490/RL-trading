"""Locked identities for the one-session downside probability study."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised import carry_spec

ROOT = carry_spec.ROOT
PROTOCOL = "de87f2531674ab727db150714131fbdbe1741aa7a65ce47f0e141e7c373a4b9a"
PAYLOAD = "d73c01891c40f1a14b996019fc1816ca66c63f2128e557446dc447bbfacef1ee"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/session_risk.json").read_bytes())
    if digest(spec) != PROTOCOL or spec["parent"] != carry_spec.PAYLOAD:
        raise ValueError("fixed session risk protocol required")
    return spec
