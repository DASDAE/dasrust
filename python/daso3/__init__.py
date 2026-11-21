"""dascore's namespace, with daso3's implementations in place."""

import importlib

import dascore

from daso3 import core as core
from daso3._engine import __version__ as __version__


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore, submodules included."""
    try:
        return getattr(dascore, name)
    except AttributeError:
        pass
    try:
        return importlib.import_module(f"dascore.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"dascore.{name}":
            raise
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__():
    return sorted(set(globals()) | set(dir(dascore)))
