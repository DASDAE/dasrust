"""
dascore's `dascore.xarray`, converting to and from dasrust's objects.

`index` and `accessor` import xarray, so they are imported when asked for.
"""

import importlib

from dasrust.xarray.patch import patch_to_xarray as patch_to_xarray
from dasrust.xarray.patch import xarray_to_patch as xarray_to_patch
from dasrust.xarray.spool import spool_to_xarray as spool_to_xarray


def __getattr__(name: str):
    """Import one of dasrust's submodules on first use."""
    try:
        return importlib.import_module(f"dasrust.xarray.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"dasrust.xarray.{name}":
            raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
