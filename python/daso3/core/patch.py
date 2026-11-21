"""
daso3's Patch and PatchMeta: dascore's, holding daso3's coordinate manager.

dascore's constructors run unchanged. They are handed dascore's form of
daso3's managers and coordinates (their twins), so they build exactly what
they build from their own, and the manager they settle on becomes daso3's
where the state is set.
"""

from collections.abc import Mapping

import dascore
import dascore.proc

from daso3.core import _edge, _managed, _view
from daso3.core.coordmanager import CoordManager
from daso3.core.coords import CoordString, NumericCoord


def dascore_form(coords):
    """Coordinates as dascore reads its own: daso3 ones as their twins."""
    if isinstance(coords, CoordManager):
        return _view.manager_twin(coords)
    if isinstance(coords, Mapping):
        return {name: _twinned(value) for name, value in coords.items()}
    return coords


def _twinned(value):
    """A coordinate input with any daso3 coordinate in it as its twin."""
    if isinstance(value, tuple) and len(value) == 2:
        return value[0], _twinned(value[1])
    return _view.twin(value) if isinstance(value, NumericCoord | CoordString) else value


class PatchMeta(dascore.PatchMeta):
    """dascore's PatchMeta, holding a daso3 coordinate manager."""

    def __init__(
        self,
        coords=None,
        dims=None,
        attrs=None,
        dtype=None,
        backend="numpy",
        source=None,
    ):
        coords = dascore_form(coords)
        super().__init__(coords, dims, attrs, dtype, backend, source)

    def _set_state(self, coords, attrs, source):
        super()._set_state(_managed.manager_of(coords), attrs, source)

    def update(
        self, data=None, coords=None, dims=None, attrs=None, dtype=None, source=None
    ):
        """Return a copy with replaced data, coords, dims, or attrs."""
        coords = dascore_form(self.coords if coords is None else coords)
        return dascore.proc.update(self, data, coords, dims, attrs, dtype, source)

    new = replace = update


class Patch(dascore.Patch, PatchMeta):
    """dascore's Patch, holding a daso3 coordinate manager."""

    def __init__(
        self, data=None, coords=None, dims=None, attrs=None, dtype=None, source=None
    ):
        if dims is None and isinstance(data, Patch):
            # dascore reads the dims of a manager of its own class only
            dims = data.dims
        coords = dascore_form(coords)
        super().__init__(data, coords, dims, attrs, dtype, source)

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
PatchMeta.update.__doc__ = dascore.proc.update.__doc__
