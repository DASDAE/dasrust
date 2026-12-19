"""
dascore's `dascore.io`, its conversions handing back dasrust's objects.

Importing it puts dasrust's `io` namespaces on dasrust's patches and spools.
"""

import dascore.io

from dasrust import _borrowed, _engine
from dasrust.core import Patch, Spool
from dasrust.xarray import patch_to_xarray as patch_to_xarray
from dasrust.xarray import spool_to_xarray as spool_to_xarray
from dasrust.xarray import xarray_to_patch as xarray_to_patch


def obspy_to_patch(stream, dim="distance"):
    """
    Convert an obspy stream to a dasrust patch.

    See <https://dascore.org/api/dascore/utils/io/obspy_to_patch.html>.
    """
    return _engine.from_dascore(dascore.io.obspy_to_patch(stream, dim))


class PatchIO(dascore.io.PatchIO):
    """dascore's patch IO namespace on numpy views, to xarray through dasrust."""

    name = None
    to_xarray = patch_to_xarray


class SpoolIO(dascore.io.SpoolIO):
    """dascore's spool IO namespace, converting to xarray through dasrust."""

    name = None
    to_xarray = spool_to_xarray


Patch.io = _engine.viewed_namespace(PatchIO)
Spool.io = _engine.viewed_namespace(SpoolIO)


def __getattr__(name: str):
    """Forward one of dascore.io's public names dasrust doesn't define."""
    return _borrowed.forward("io", name)
