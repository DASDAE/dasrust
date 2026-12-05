"""
dascore's lazy xarray index, serving daso3's coordinates.

dascore's `CoordIndex` asks the coordinate it holds for labels; daso3's
builds, compares and joins daso3's coordinates where dascore's builds its
own. Importing this module imports xarray.
"""

from itertools import pairwise

import numpy as np
from dascore.exceptions import CoordError

from daso3 import _borrowed
from daso3._borrowed import index
from daso3.core.coords import NumericCoord, concat_coords, get_coord


def is_servable(coord) -> bool:
    """Whether `CoordIndex` can serve a coordinate's labels."""
    if isinstance(coord, NumericCoord) and coord.runs_count > 1:
        return True
    # one label repeated is no index
    return bool(getattr(coord, "evenly_sampled", False) and coord.step)


def _twin(coord):
    """
    The dascore coordinate of the same labels, which dascore's lookups read,
    as daso3's can not where daso3 holds the values only (float16, complex).
    """
    if not isinstance(coord, NumericCoord | _borrowed.index_NumericCoord):
        return _borrowed.CoordString(values=coord.values)
    return _borrowed.index_NumericCoord(
        runs=coord.runs,
        sources=coord.sources,
        dtype=coord.dtype,
        units=coord.unit_str,
        step=coord.step,
    )


def _held(labels, units):
    """A coordinate holding these labels as they are."""
    if np.asarray(labels).dtype.kind in "USO":
        return get_coord(data=labels, units=units)
    return NumericCoord.from_labels(labels, units=units)


def _same_labels(first, second) -> bool:
    """Whether two coordinates label their samples alike, as dascore compares."""
    return _borrowed._same_labels(_twin(first), _twin(second))


def _chained(coords):
    """The coordinates end to end, or None where they do not chain in order."""
    try:
        out = concat_coords(*coords)
    except CoordError:
        return None
    spans = [(x.min(), x.max()) for x in coords]
    spans = spans if out.sorted else spans[::-1]
    ordered = all(a[1] < b[0] for a, b in pairwise(spans))
    exact = all(getattr(x, "exact", True) for x in out.runs)
    return out if ordered and exact and is_servable(out) else None


class CoordTransform(_borrowed.CoordTransform):
    """
    dascore's positions-to-labels transform, over a daso3 coordinate.

    See <https://dascore.org/api/dascore/xarray/index/CoordTransform.html>.
    """

    def _theirs(self):
        """The dascore transform over the twin of the coordinate."""
        return _borrowed.CoordTransform(
            self.coord_names[0], _twin(self.coord), self.dim
        )

    def forward(self, dim_positions) -> dict:
        """The labels at these positions."""
        return self._theirs().forward(dim_positions)

    def reverse(self, coord_labels) -> dict:
        """The positions of the samples nearest the labels, as dascore finds them."""
        return self._theirs().reverse(coord_labels)

    def equals(self, other, exclude=None, **kwargs) -> bool:
        """Two transforms are equal when they label every sample alike."""
        return (
            isinstance(other, _borrowed.CoordTransform)
            and self.dims == other.dims
            and _same_labels(self.coord, other.coord)
        )


class CoordIndex(_borrowed.CoordIndex):
    """
    dascore's lazy xarray index, serving a daso3 coordinate.

    See <https://dascore.org/api/dascore/xarray/index/CoordIndex.html>.
    """

    @classmethod
    def from_variables(cls, variables, *, options):
        """Build from one coordinate variable, as ``set_xindex`` asks."""
        if len(variables) != 1:
            msg = f"CoordIndex serves one coordinate, got {list(variables)}."
            raise ValueError(msg)
        ((name, variable),) = variables.items()
        if variable.ndim != 1:
            msg = f"CoordIndex serves a one-dimensional coordinate, not {name!r}."
            raise ValueError(msg)
        coord = get_coord(data=np.asarray(variable.values), snap=False)
        if (units := variable.attrs.get("units")) and coord.dtype.kind not in "mM":
            coord = coord.set_units(units)
        return cls(CoordTransform(name, coord, variable.dims[0]))

    @classmethod
    def from_coord(cls, name, coord):
        """Serve a range or segmented daso3 coordinate as ``name``."""
        assert is_servable(coord), f"{type(coord).__name__} is not servable"
        return cls(CoordTransform(name, coord))

    def _with(self, coord):
        """An index serving another coordinate under these names."""
        name = self.transform.coord_names[0]
        return type(self)(CoordTransform(name, coord, self.dim))

    def sel(self, labels, method=None, tolerance=None):
        """Resolve label selection as `Patch.sel` does, by dascore's lookup."""
        return _borrowed.CoordIndex(self.transform._theirs()).sel(
            labels, method, tolerance
        )

    def _picked(self, positions):
        """An index holding the labels at these positions."""
        return self._with(_held(self._labels(positions), self.coordinate.units))

    @classmethod
    def concat(cls, indexes, dim, positions=None):
        """Concatenate indexes, staying lazy where their coordinates chain."""
        if not all(isinstance(x, CoordIndex) for x in indexes):
            return super().concat(indexes, dim, positions)
        first, coords = indexes[0], [x.coordinate for x in indexes]
        if positions is None and (out := _chained(coords)) is not None:
            return first._with(out)
        labels = np.concatenate(
            [x._labels(np.arange(len(x.coordinate))) for x in indexes]
        )
        if positions is not None:
            labels = labels[np.argsort(np.concatenate([list(x) for x in positions]))]
        return first._with(_held(labels, first.coordinate.units))


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.xarray.index."""
    return getattr(index, name)
