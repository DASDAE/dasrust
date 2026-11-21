"""daso3's coordinates, coordinate manager and patches, with dascore's API."""

import dascore.core

from daso3._engine import (
    CoordManager,
    CoordString,
    NumericCoord,
    concat_coords,
    get_coord,
    get_coord_manager,
)
from daso3.core._summary import CoordSummary
from daso3.core.patch import Patch, PatchMeta
from daso3.core.spool import BaseSpool, Spool, spool

__all__ = [
    "BaseSpool",
    "CoordManager",
    "CoordString",
    "CoordSummary",
    "NumericCoord",
    "Patch",
    "PatchMeta",
    "Spool",
    "concat_coords",
    "get_coord",
    "get_coord_manager",
    "spool",
]


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.core."""
    return getattr(dascore.core, name)
