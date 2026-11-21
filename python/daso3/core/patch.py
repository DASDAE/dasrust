"""
daso3's Patch and PatchMeta: dascore's, holding daso3's coordinate manager.

dascore builds a patch's manager, and an operation's coordinates, with the
patch class's provider, which is daso3's (`dascore.core.provider`).
"""

import dascore
from dascore.core.provider import CoordManagerLike, CoordProvider, NumericCoordLike

from daso3._engine import CoordManager, NumericCoord, get_coord, get_coord_manager

NumericCoordLike.register(NumericCoord)
CoordManagerLike.register(CoordManager)


class PatchMeta(dascore.PatchMeta):
    """
    dascore's PatchMeta, holding a daso3 coordinate manager.

    See <https://dascore.org/api/dascore/core/patch_meta/PatchMeta.html>.
    """

    _provider = CoordProvider(get_coord, get_coord_manager)


class Patch(dascore.Patch, PatchMeta):
    """
    dascore's Patch, holding a daso3 coordinate manager.

    See <https://dascore.org/api/dascore/core/patch/Patch.html>.
    """

    def drop_data(self):
        """Return this patch's metadata, as daso3's PatchMeta."""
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
