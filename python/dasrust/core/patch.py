"""
dasrust's Patch and PatchMeta: dascore's, holding dasrust's coordinate manager.

dascore builds a patch's manager, and an operation's coordinates, with the
patch class's provider, which is dasrust's (`dascore.core.provider`). Data
may be unread, of `lazy[dasrust]`: windows compose and steps chain on them.
"""

import dascore
from dascore.extensions import Provider

from dasrust import _engine


class PatchMeta(dascore.PatchMeta):
    """
    dascore's PatchMeta, holding a dasrust coordinate manager.

    See <https://dascore.org/api/dascore/core/patch_meta/PatchMeta.html>.
    """

    _provider = Provider(
        _engine.get_coord, _engine.get_coord_manager, _engine.LazyArray
    )


class Patch(dascore.Patch, PatchMeta):
    """
    dascore's Patch, holding a dasrust coordinate manager and maybe lazy data.

    See <https://dascore.org/api/dascore/core/patch/Patch.html>.
    """

    data = property(_engine.patch_data)
    backend = property(_engine.patch_backend)
    set_backend = _engine.patch_set_backend
    load = _engine.patch_load
    drop_data = _engine.patch_drop_data
    _reattach = _engine.patch_reattach
    select = _engine.Lazily(dascore.Patch.select)
    unselect = _engine.Lazily(dascore.Patch.unselect)
    order = _engine.Lazily(dascore.Patch.order)
    isel = _engine.Lazily(dascore.Patch.isel)
    sel = _engine.Lazily(dascore.Patch.sel)
    transpose = _engine.Lazily(dascore.Patch.transpose)
    squeeze = _engine.Lazily(dascore.Patch.squeeze)
    append_dims = _engine.Lazily(dascore.Patch.append_dims)


PatchMeta._patch_type = Patch
_engine.viewed_methods(Patch)
