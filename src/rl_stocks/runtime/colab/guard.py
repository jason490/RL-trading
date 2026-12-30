"""Owned Colab CPU checks for fitting and remote workers."""

import os
from pathlib import Path
import sys

import torch


def require_colab_cpu():
    if (sys.version_info[:2] != (3, 13) or not os.environ.get("COLAB_RELEASE_TAG")
            or Path.cwd() != Path("/content/rl-stocks") or torch.cuda.is_available()):
        raise RuntimeError("recurrent SAC updates require default Python3.13 in owned Colab CPU")
