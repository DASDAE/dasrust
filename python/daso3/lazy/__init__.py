"""
daso3's lazy arrays, with dascore's `dascore._lazy` modules for the rest.

`daso3.lazy.array.LazyArray` is the engine's: a recipe filled once, with
the interpreter released, then held. Every other module is dascore's.
"""

from daso3 import _borrowed
from daso3.lazy import array as array
from daso3.lazy.array import LazyArray as LazyArray


def __getattr__(name: str):
    """Forward a submodule daso3 doesn't define to dascore._lazy."""
    return _borrowed.forward("lazy", name)
