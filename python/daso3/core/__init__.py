"""daso3's coordinates, coordinate manager and patches, with dascore's API."""

import dascore.core

from daso3._engine import CoordManager as CoordManager
from daso3._engine import get_coord_manager as get_coord_manager
from daso3.core import coords as coords
from daso3.core import spool as spool
from daso3.core.coords import CoordString as CoordString
from daso3.core.coords import CoordSummary as CoordSummary
from daso3.core.coords import NumericCoord as NumericCoord
from daso3.core.coords import concat_coords as concat_coords
from daso3.core.coords import get_coord as get_coord
from daso3.core.patch import Patch as Patch
from daso3.core.patch import PatchMeta as PatchMeta
from daso3.core.spool import BaseSpool as BaseSpool
from daso3.core.spool import Spool as Spool


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.core."""
    return getattr(dascore.core, name)
