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

provider.NumericCoordLike.register(_engine.NumericCoord)
provider.CoordManagerLike.register(_engine.CoordManager)
provider.LazyArrayLike.register(_engine.LazyArray)


class PatchMeta(dascore.PatchMeta):
    """
    dascore's PatchMeta, holding a daso3 coordinate manager.

    See <https://dascore.org/api/dascore/core/patch_meta/PatchMeta.html>.
    """

    _provider = provider.Provider(
        _engine.get_coord, _engine.get_coord_manager, _engine.LazyArray
    )


class Patch(dascore.Patch, PatchMeta):
    """
    dascore's Patch, holding a daso3 coordinate manager and maybe lazy data.

    See <https://dascore.org/api/dascore/core/patch/Patch.html>.
    """

    data = property(_engine.patch_data)
    load = _engine.patch_load
    select = _engine.Lazily(dascore.Patch.select)
    unselect = _engine.Lazily(dascore.Patch.unselect)
    order = _engine.Lazily(dascore.Patch.order)
    isel = _engine.Lazily(dascore.Patch.isel)
    sel = _engine.Lazily(dascore.Patch.sel)
    transpose = _engine.Lazily(dascore.Patch.transpose)
    squeeze = _engine.Lazily(dascore.Patch.squeeze)
    append_dims = _engine.Lazily(dascore.Patch.append_dims)

    drop_data = _engine.patch_drop_data


PatchMeta._patch_type = Patch
_engine.viewed_methods(Patch)
