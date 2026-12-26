"""Install a one-shot expiry timer inside this owned peer-study kernel."""

import json
import math
import os
from pathlib import Path
import sys
from threading import Timer
import time


def arm(deadline, release, *, clock=time.time, timer=Timer):
    delay = deadline - clock()
    if not math.isfinite(delay) or not 0 < delay <= 3600:
        raise ValueError("valid remaining peer job time required")
    expiry = timer(delay, release)
    expiry.daemon = True
    expiry.start()


def main():
    if not os.environ.get("COLAB_RELEASE_TAG") or not os.environ.get("TBE_RUNTIME_ADDR"):
        raise RuntimeError("managed Colab kernel required")
    from google.colab import runtime

    deadline = float(os.environ["RL_ALLOCATION_DEADLINE"])
    arm(deadline, runtime.unassign)
    record = dict(python=list(sys.version_info[:3]), executable=sys.executable,
                  supported=sys.version_info[:2] == (3, 13), expiry_armed=deadline)
    Path("/content/task-reference-kernel.json").write_text(json.dumps(record, sort_keys=True))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
