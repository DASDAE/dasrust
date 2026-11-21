"""
daso3's lazy arrays, with dascore's `dascore.lazy` modules for the rest.

`daso3.lazy.array.LazyArray` is the engine's: a recipe filled once, with
the interpreter released, then held. Every other module is dascore's.
"""

import importlib

from daso3.lazy import array as array
from daso3.lazy.array import LazyArray as LazyArray


def __getattr__(name: str):
    """Forward a submodule daso3 doesn't define to dascore.lazy."""
    try:
        return importlib.import_module(f"dascore.lazy.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"dascore.lazy.{name}":
            raise
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
