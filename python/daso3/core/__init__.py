"""daso3's coordinates and coordinate manager, with dascore's API."""

import dascore.core

from daso3.core.coordmanager import CoordManager, get_coord_manager
from daso3.core.coords import (
    CoordString,
    CoordSummary,
    NumericCoord,
    concat_coords,
    get_coord,
)
from daso3.core.patch import Patch, PatchMeta

__all__ = [
    "CoordManager",
    "CoordString",
    "CoordSummary",
    "NumericCoord",
    "Patch",
    "PatchMeta",
    "concat_coords",
    "get_coord",
    "get_coord_manager",
]


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.core."""
    return getattr(dascore.core, name)
