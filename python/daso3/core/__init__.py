"""daso3's coordinates and coordinate manager, with dascore's API."""

import dascore.core

from daso3.core.coords import CoordSummary, NumericCoord, concat_coords, get_coord

__all__ = ["CoordSummary", "NumericCoord", "concat_coords", "get_coord"]


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.core."""
    return getattr(dascore.core, name)
