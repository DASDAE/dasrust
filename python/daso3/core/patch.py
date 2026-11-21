"""
daso3's Patch and PatchMeta: dascore's, holding daso3's coordinate manager.

dascore builds a patch's manager, and an operation's coordinates, with the
patch class's provider, which is daso3's (`dascore.core.provider`). A
patch's data may be a lazy array, read once when asked for; the methods
that take windows of it or move its axes run on it unread.
"""

import dascore
from dascore.core import provider

from daso3 import _engine
from daso3._engine import Lazily

provider.NumericCoordLike.register(_engine.NumericCoord)
provider.CoordManagerLike.register(_engine.CoordManager)
provider.LazyArrayLike.register(_engine.LazyArray)


class PatchMeta(dascore.PatchMeta):
    """
    dascore's PatchMeta, holding a daso3 coordinate manager.

    See <https://dascore.org/api/dascore/core/patch_meta/PatchMeta.html>.
    """

    _provider = provider.CoordProvider(_engine.get_coord, _engine.get_coord_manager)


class Patch(dascore.Patch, PatchMeta):
    """
    dascore's Patch, holding a daso3 coordinate manager and maybe lazy data.

    See <https://dascore.org/api/dascore/core/patch/Patch.html>.
    """

    data = property(_engine.patch_data)
    select = Lazily(dascore.Patch.select)
    unselect = Lazily(dascore.Patch.unselect)
    order = Lazily(dascore.Patch.order)
    isel = Lazily(dascore.Patch.isel)
    sel = Lazily(dascore.Patch.sel)
    transpose = Lazily(dascore.Patch.transpose)
    squeeze = Lazily(dascore.Patch.squeeze)
    append_dims = Lazily(dascore.Patch.append_dims)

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
