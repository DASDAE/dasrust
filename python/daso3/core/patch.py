"""
daso3's Patch and PatchMeta: dascore's, holding daso3's coordinate manager.

dascore builds a patch's manager, and an operation's coordinates, with the
patch class's provider, which is daso3's (`dascore.core.provider`).
"""

import dascore
from dascore.core.provider import CoordManagerLike, CoordProvider, NumericCoordLike

from daso3.core import _edge
from daso3.core.coordmanager import CoordManager, get_coord_manager
from daso3.core.coords import NumericCoord, get_coord

NumericCoordLike.register(NumericCoord)
CoordManagerLike.register(CoordManager)


class PatchMeta(dascore.PatchMeta):
    """dascore's PatchMeta, holding a daso3 coordinate manager."""

    _provider = CoordProvider(get_coord, get_coord_manager)


class Patch(dascore.Patch, PatchMeta):
    """dascore's Patch, holding a daso3 coordinate manager."""

    def drop_data(self):
        """Return this patch's metadata, without its data."""
        out = PatchMeta(
            coords=self.coords,
            attrs=self.attrs,
            dtype=self.dtype,
            backend=self.backend,
            source=self._source,
        )
        out._patch_type = type(self)
        return out


PatchMeta._patch_type = Patch


def from_dascore(patch):
    """The daso3 patch of a dascore one: its data, attrs and source as they are."""
    out = Patch(patch)
    out._source = patch._source
    return out


for _cls, _source in ((PatchMeta, dascore.PatchMeta), (Patch, dascore.Patch)):
    _edge.adopt_docs(_cls, _source)
