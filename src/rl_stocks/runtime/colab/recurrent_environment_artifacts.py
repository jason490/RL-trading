"""Compatibility import path for closed-study reproduction."""
from importlib import import_module as _import_module

_TARGET = 'rl_stocks.legacy_studies.runtime.colab.recurrent_environment_artifacts'
_mod = _import_module(_TARGET)
_SKIP = {"__name__", "__loader__", "__package__", "__spec__", "__cached__", "__builtins__", "__path__"}
globals().update({k: v for k, v in _mod.__dict__.items() if k not in _SKIP})

def __getattr__(name):
    return getattr(_mod, name)

def __dir__():
    return sorted(set(globals()) | set(dir(_mod)))

if __name__ == "__main__":
    import runpy as _runpy
    _runpy.run_module(_TARGET, run_name="__main__")
