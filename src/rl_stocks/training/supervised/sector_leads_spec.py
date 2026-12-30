"""Single registered prediction study on liquid sector proxies."""

import json

from rl_stocks.core.contracts import digest
from rl_stocks.training.supervised.carry_spec import ROOT

PROTOCOL = "cb333a7945a4ecc5124308fbc3e02bcd22c7ef784a3fa32807a4bd7ec2369156"
PAYLOAD = "6e7df45acc37a55012c96759a8be8140d4afea02427be7499fb54bf3377264d0"


def protocol():
    spec = json.loads((ROOT / "configs/experiments/sector_leads.json").read_bytes())
    if digest(spec) != PROTOCOL:
        raise ValueError("registered sector lead study required")
    return spec
