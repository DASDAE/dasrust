"""daso3's coordinate manager, with dascore's API."""

import math

import dascore.core.coordmanager as dcm
import numpy as np
from dascore.exceptions import CoordError
from dascore.utils.display import RichRepr
from dascore.utils.indexing import get_indexers
from dascore.utils.misc import iterate

from daso3 import _engine
from daso3.core import _edge, _managed, _view


class CoordManager(RichRepr):
    """dascore's CoordManager, held by the engine."""

    __slots__ = ("_e",)

    dims = property(lambda self: self._e.dims, doc="The dimension names.")
    scalar = property(lambda self: self._e.scalar, doc="Whether the data is a scalar.")
    coord_map = property(lambda self: self._e.coord_map, doc="{name: coordinate}.")
    dim_map = property(lambda self: self._e.dim_map, doc="{name: dimensions}.")
    shape = property(lambda self: self._e.shape, doc="The data's shape.")
    size = property(lambda self: math.prod(self._e.shape), doc="The data's size.")
    ndim = property(lambda self: len(self._e.dims), doc="The number of dimensions.")
    coord_shapes = property(lambda self: self._e.coord_shapes(), doc="{name: shape}.")
    dim_to_coord_map = property(
        lambda self: self._e.dim_to_coord_map(), doc="{dimension: coordinates}."
    )

    def __init__(self, *, dims, coord_map, dim_map, scalar=False):
        entries = [(n, dim_map[n], _managed.held(c)) for n, c in coord_map.items()]
        self._e = _engine.manager_new(list(dims), entries, scalar)

    def __getitem__(self, item):
        return self._e.coord(item)

    def __getattr__(self, item):
        if item == "_e":
            raise AttributeError(item)
        try:
            return self._e.coord(item)
        except CoordError as exc:
            private = f"dascore private `{item}` is not provided by daso3"
            message = private if item.startswith("_") else exc.args[0]
            raise AttributeError(message) from None

    def __iter__(self):
        yield from self.coord_map.items()

    def items(self):
        """`(name, (dims, coord))` of each coordinate, which dascore's own
        conversion reads from a manager that is not its class.
        """
        return self.get_coord_tuple_map().items()

    def __contains__(self, key):
        return key in self.coord_map

    def update(self, /, **kwargs):
        """Update the coordinates, return a new Coordinate Manager."""
        return _managed.updated(self, kwargs)

    update_coords = update

    def _update_grid(self, *dims, **kwargs):
        return _managed.updated(self, kwargs, dims)

    def drop_associated(self, dim, action):
        """Drop, with a warning, the non-dimensional coordinates along a dimension."""
        return _managed.wrap(self._e.drop_associated(dim, action), self)

    def sort(self, *coords, array=None, reverse=False):
        """Sort coordinates."""
        names = self._e.sort_plan(list(coords) or None, reverse)
        if not names:
            return self, array
        sorts = [(name, *self.coord_map[name].sort(reverse=reverse)) for name in names]
        engine, axes = self._e.sorted(sorts, _edge.max_index_runs())
        for (_, _, indexer), axis in zip(sorts, axes, strict=True):
            if array is not None:
                array = array[_managed.axis_key(len(self.shape), axis, indexer)]
        return _managed.wrap(engine, self), array

    def snap(self, *coords, array=None, reverse=False, step=None, max_shift=None):
        """Force the specified coordinates to be monotonic and evenly sampled."""
        names = coords or self.dims
        cm, array = self.sort(*names, array=array, reverse=reverse)
        snapped = [
            (n, cm.coord_map[n].snap(step=step, max_shift=max_shift, warn=True))
            for n in names
        ]
        return _managed.wrap(cm._e.snapped(snapped, _edge.max_index_runs()), cm), array

    def new(self, dims=None, coord_map=None, dim_map=None, **kwargs):
        """Return a new coordmanager with specified attributes replaced."""
        scalar = kwargs.pop("scalar", self.scalar)
        held = None
        if coord_map is not None:
            held = {k: _managed.held(v) for k, v in coord_map.items()}
        dims = None if dims is None else list(dims)
        dim_map = None if dim_map is None else dict(dim_map)
        return _managed.wrap(self._e.new(dims, held, dim_map, scalar), self)

    def drop_coords(self, *coords, array=None):
        """Drop one or more coordinates."""
        names = list({x for coord in coords for x in iterate(coord)})
        engine, index = self._e.drop(names)
        array = array if index is None else dcm._apply_union_indexers(index, array)
        return _managed.wrap(engine, self), array

    def disassociate_coord(self, *coord):
        """Disassociate some coordinates from dimensions."""
        engine = self._e.disassociate(list(coord), _edge.max_index_runs())
        return _managed.wrap(engine, self)

    def drop_disassociated_coords(self):
        """Drop all coordinates not associated with a dimension."""
        return self.drop_coords(*self._e.disassociated_names())

    def drop_private_coords(self, array=None):
        """Drop all coordinates whose name begin with an underscore."""
        return self.drop_coords(*self._e.private_names(), array=array)

    def set_dims(self, **kwargs):
        """Set dimension to non-dimensional coordinate."""
        return _managed.wrap(self._e.set_dims(list(kwargs.items())), self)

    def select(self, array=None, relative=False, samples=False, **kwargs):
        """Perform selection on coordinates."""
        how = ("select", relative, samples, False, None)
        return _managed.selected(self, kwargs, array, how)

    def select_indexers(self, *, relative=False, samples=False, **kwargs):
        """Select coordinates and return positional indexers on their original grid."""
        indexers = {}
        how = ("select", relative, samples, False, indexers)
        coords, _ = _managed.selected(self, kwargs, None, how)
        return coords, indexers

    def _select(
        self,
        queries,
        array=None,
        *,
        operation="select",
        relative=False,
        samples=False,
        drop=False,
        _indexers=None,
    ):
        how = (operation, relative, samples, drop, _indexers)
        return _managed.selected(self, queries, array, how)

    def isel(
        self,
        indexers=None,
        *,
        array=None,
        drop=False,
        missing_dims="raise",
        **indexers_kwargs,
    ):
        """Index dimensions by position, reducing scalar-indexed axes."""
        requested = get_indexers(indexers, indexers_kwargs, self.dims, missing_dims)
        how = ("isel", False, False, drop, None)
        return _managed.selected(self, requested, array, how)

    def order(self, array=None, relative=False, samples=False, **kwargs):
        """Perform value-based ordering on coordinates."""
        how = ("order", relative, samples, False, None)
        return _managed.selected(self, kwargs, array, how)

    def make_broadcastable_to(self, shape, *, drop_coords=False):
        """Try to make coord manager broadcastable to a given shape."""
        target = np.broadcast_shapes(self.shape, shape)
        engine = self._e.broadcast(list(target), drop_coords, _edge.max_index_runs())
        return _managed.wrap(engine, self)

    def _repr_section(self, depth=0):
        return _view.manager_twin(self)._repr_section(depth)

    def __rich__(self):
        return _view.manager_twin(self).__rich__()

    def get_axis(self, dim):
        """Get the axis corresponding to a Patch dimension."""
        return self._e.axis(dim)

    def equals(self, other):
        """Return True if other coordinates are approx equal."""
        return isinstance(other, CoordManager) and self._e.equals(other._e)

    __eq__ = equals

    def validate_data(self, data):
        """Ensure data conforms to coordinates."""
        data = np.asarray([]) if data is None else data
        self._e.check_shape(list(data.shape))
        return data

    def get_coord_tuple_map(self):
        """Return a mapping of {coord_name: (dims, coord)}."""
        return {name: (dims, coord) for name, dims, coord in self._e.entries()}

    _get_dim_coord_dict = get_coord_tuple_map

    def _get_coord_dims_tuple(self):
        return tuple((name, *dims) for name, dims, _ in self._e.entries())

    def set_units(self, **kwargs):
        """Set the units of the coordinate manager."""
        return self._units(kwargs, "set_units")

    def convert_units(self, **kwargs):
        """Convert units in coords according to kwargs."""
        return self._units(kwargs, "convert_units")

    def _units(self, kwargs, method):
        new = {}
        for name, key in self._e.unit_targets(list(kwargs)):
            coord = self.coord_map[name]
            if (out := getattr(coord, method)(kwargs[key])) is not coord:
                new[name] = out
        return _managed.wrap(self._e.replaced(new), self)

    def simplify_units(self):
        """Simplify all units in the coordinates."""
        new = {}
        for name, coord in self.coord_map.items():
            if (out := coord.simplify_units()) is not coord:
                new[name] = out
        return _managed.wrap(self._e.replaced(new), self)

    def transpose(self, *dims):
        """Transpose the coordinates."""
        given = [None if d is ... else d for d in dims]
        return _managed.wrap(self._e.transpose(given), self)

    def rename_coord(self, /, **kwargs):
        """Rename the coordinates or dimensions."""
        return _managed.wrap(self._e.rename(list(kwargs.items())), self)

    def squeeze(self, dim=None):
        """Squeeze length one dimensions."""
        dims = None if dim is None else list(iterate(dim))
        return _managed.wrap(self._e.squeeze(dims), self)

    def decimate(self, **kwargs):
        """Evenly subsample along some dimension."""
        engine = self._e.decimate(list(kwargs.items()), _edge.max_index_runs())
        out = _managed.wrap(engine, self)
        dim, value = next(iter(kwargs.items()))
        steps = tuple(slice(None, None, value if d == dim else None) for d in out.dims)
        return out, steps

    def keys(self):
        """Return the keys (coordinates) in the coord manager."""
        return self.coord_map.keys()

    def to_summary_dict(self):
        """Convert the contents of the coordinate manager to a summary dict."""
        return {n: c.to_summary(dims=d) for n, d, c in self._e.entries()}

    def _get_dim_summary(self):
        info = {"dims": ",".join(self.dims)}
        for dim in self.dims:
            coord = self.coord_map[dim]
            start = coord.min()
            info[f"{dim}_min"], info[f"{dim}_max"] = start, coord.max()
            info[f"{dim}_step"] = _managed.typed_step(coord.step, start)
        return info

    def get_coord(self, coord_name):
        """Retrieve a single coordinate from the coordinate manager."""
        return self._e.coord(coord_name)

    def min(self, coord_name):
        """Return the minimum value of a coordinate."""
        return self.get_coord(coord_name).min()

    def max(self, coord_name):
        """Return the maximum value of a coordinate."""
        return self.get_coord(coord_name).max()

    def step(self, coord_name):
        """Return the coordinate step."""
        return self.get_coord(coord_name).step

    def get_array(self, coord_name):
        """Return the coordinate values as a numpy array."""
        return np.asarray(self.get_coord(coord_name))

    def coord_size(self, coord_name):
        """Return the coordinate size."""
        return self.get_coord(coord_name).size

    def coord_range(self, coord_name):
        """Return a scaler value for the coordinate (e.g., number of seconds)."""
        return self.get_coord(coord_name).coord_range()

    def flip(self, *dims):
        """Flip one or more coordinates."""
        return _managed.wrap(self._e.flip(list(dims), _edge.max_index_runs()), self)

    def __reduce__(self):
        return _managed.rebuild, (self.dims, self.scalar, self._e.entries())


def get_coord_manager(coords=None, dims=None, shape=None):
    """Create a coordinate manager."""
    dims = None if dims is None else tuple(dims)
    manager = _managed.manager_of(coords)
    if manager is None:
        return _managed.built(coords, dims, shape)
    listed = None if dims is None else list(dims)
    sized = None if shape is None else list(shape)
    return _managed.wrap(manager._e.renamed(listed, sized), manager)


_edge.adopt_docs(CoordManager, dcm.CoordManager)
get_coord_manager.__doc__ = dcm.get_coord_manager.__doc__
