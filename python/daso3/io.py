"""
dascore's `dascore.io`, its conversions handing back daso3's objects.

Importing it puts daso3's `io` namespaces on daso3's patches and spools.
"""

import dascore.io

from daso3 import _engine
from daso3.core import Patch, Spool
from daso3.xarray import patch_to_xarray as patch_to_xarray
from daso3.xarray import spool_to_xarray as spool_to_xarray
from daso3.xarray import xarray_to_patch as xarray_to_patch


def obspy_to_patch(stream, dim="distance"):
    """
    Convert an obspy stream to a daso3 patch.

    See <https://dascore.org/api/dascore/utils/io/obspy_to_patch.html>.
    """
    return _engine.from_dascore(dascore.io.obspy_to_patch(stream, dim))


class PatchIO(dascore.io.PatchIO):
    """dascore's patch IO namespace, converting to xarray through daso3."""

    name = None
    to_xarray = patch_to_xarray


class SpoolIO(dascore.io.SpoolIO):
    """dascore's spool IO namespace, converting to xarray through daso3."""

    name = None
    to_xarray = spool_to_xarray


Patch.io = property(PatchIO, doc="dascore's IO methods, through daso3.")
Spool.io = property(SpoolIO, doc="dascore's IO methods, through daso3.")


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.io."""
    return getattr(dascore.io, name)
