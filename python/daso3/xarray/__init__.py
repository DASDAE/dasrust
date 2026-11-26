"""
dascore's `dascore.xarray`, converting to and from daso3's objects.

`index` and `methods` (daso3's ``.dc`` accessor) import xarray, so they are
imported when asked for; a submodule daso3 does not define is dascore's.
"""

import importlib

from daso3.xarray.patch import patch_to_xarray as patch_to_xarray
from daso3.xarray.patch import xarray_to_patch as xarray_to_patch
from daso3.xarray.spool import spool_to_xarray as spool_to_xarray


def __getattr__(name: str):
    """Import a submodule on first use, daso3's or else dascore's."""
    for package in ("daso3.xarray", "dascore.xarray"):
        try:
            return importlib.import_module(f"{package}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{package}.{name}":
                raise
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
